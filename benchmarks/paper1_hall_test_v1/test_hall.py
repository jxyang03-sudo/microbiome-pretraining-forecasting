"""Local tests on invented data only. Run with U1_PACKAGE=unified_abc_v1_frozen."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from . import panel as p, weights as w, overlap

if p.frozen.PACKAGE != "unified_abc_v1_frozen":
    raise RuntimeError("Set U1_PACKAGE=unified_abc_v1_frozen for local synthetic checks")
C, DS, M, PT = (p.frozen.module(x) for x in ("cohorts", "downstream", "models", "pretrain"))


def setUpModule():
    torch.set_num_threads(1)


def fixture():
    space = C.Space()
    space.n_people, space.names = 1536, ["alpha", "rare", "other"]
    space.M = np.eye(3)[[0, 1, 1, 2]]
    space.eps, space.mean, space.sd = .01, np.array([1., 0., -1.]), np.array([.5, 1., 2.])
    days = np.array([0, 28, 28, 56, 57, 421, 0, 7, 100])
    x = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0],
                  [0, 0, 1, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 2, 3, 4], [3, 0, 1, 0]], float)
    return space, dict(hallab_w=days/7., hallab_off=np.array([0, 6, 9]), hallab_X=x,
                       hallab_pid=np.array(["HallAB|Z", "HallAB|A"]), species=np.array(list("abcd")))


def sample(cache, space, params=C.HMP2):
    return p.make_panel(cache, params, space, p.calendar(cache, 2)[1], 2)


class Temporary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.space, self.cache = fixture()


class TestInput(Temporary):
    def test_date_only_counts_and_rounding(self):
        class Guard(dict):
            def __getitem__(self, k):
                if k not in ("hallab_w", "hallab_off"):
                    raise AssertionError(k)
                return super().__getitem__(k)
        z = Guard(hallab_w=np.array([0, 56.49, 56.51, 0, 70, 0, 4, 0, 0])/7.,
                  hallab_off=np.array([0, 3, 5, 7, 9]))
        _, report = p.calendar(z, 4)
        for k in ("eligible", "history_only_insufficient", "target_only_insufficient", "both_insufficient"):
            self.assertEqual(report[k], 1)
        self.assertEqual(report["gap_days"]["median"], 1)
        self.assertEqual(report["merged_duplicate_dates"], 1)

    def test_dates_does_not_unpack_other_arrays(self):
        f = self.tmp/"z.npz"
        np.savez(f, hallab_w=np.tile([0.,1.,9.],31), hallab_off=np.arange(32)*3,
                 forbidden=np.array([None], dtype=object))
        with patch.object(p, "BUILT", f), patch.object(p, "CACHE_SHA", p.sha(f)):
            self.assertEqual(p.dates()["eligible"], 31)
        with self.assertRaises(ValueError):
            p.checked(f, "wrong")

    def test_bad_offsets_and_dates(self):
        for key, vals in (("hallab_off",[0,6,8]), ("hallab_off",[0,0,9]),
                          ("hallab_w",[0.,3.,2.,3.,4.,5.,0.,1.,2.])):
            with self.assertRaises(ValueError):
                p.calendar(dict(self.cache, **{key:np.array(vals)}), 2)

    def test_merged_visits_time_and_true_zeros(self):
        z = sample(self.cache, self.space)
        self.assertEqual(z.people, ("HallAB|A","HallAB|Z"))
        self.assertEqual(z.days[1].tolist(), [0,28,56,57,421])
        report = p.calendar(self.cache,2)[1]
        self.assertEqual((report["targets_after_420"],report["total_target_visits"]), (1,3))
        b = DS.T.collate([z.rows[1]], z.inputs)
        self.assertTrue(b["cell_mask"].all() and b["q_mask"].all())
        self.assertFalse(b["targets"].any())
        self.assertEqual(b["values"].dtype, torch.float32)
        np.testing.assert_allclose(b["times"][0], [0,4,8])
        np.testing.assert_allclose(b["q_times"][0], np.array([57,421])/7.)
        h = np.log(np.array([[1.,0.,0.], [0.,.5,.5], [0.,1.,0.]])+.01)
        np.testing.assert_allclose(list(z.histories(self.space))[1][1], h-h.mean(1,keepdims=True), atol=1e-6)

    def test_invalid_compositions_even_before_merging(self):
        for v in (0, -1, np.inf, np.nan):
            self.cache["hallab_X"][1] = v
            with self.assertRaises(ValueError):
                sample(self.cache, self.space)

    def test_frozen_columns(self):
        x = self.space
        cols = list("abcd")
        digest = x.digest()
        p.validate_space(x, cols, cols, digest, (4,3))
        with self.assertRaises(ValueError):
            p.validate_space(x, cols[::-1], cols, digest, (4,3))
        x.names.reverse()
        with self.assertRaises(ValueError):
            p.validate_space(x, cols, cols, digest, (4,3))
        x.M[0,2] = 1
        with self.assertRaises(ValueError):
            p.validate_space(x, cols, cols, x.digest(), (4,3))

    def test_near_exact_and_far(self):
        a = np.eye(65)[:2]
        b = np.array([a[1]*20, a[0]*.996+a[1]*.004, a[0]*.994+a[1]*.006])
        self.assertEqual(overlap.near(a,b), {"near_pairs":2, "exact_pairs":1})
        self.assertEqual(overlap.coverage({"a","b"}, {"s"}, {"a":{"id"}})["fraction_without_accession"],.5)


class TestNetwork(Temporary):
    def invariant(self, m, params):
        net = M.make(m, 3, M.downstream_seeds(m,0,0,0), C.patch_width(params))
        if m == "TPG":
            self.assertEqual(net.encoder.P,15)
            self.assertEqual(net.encoder.window(torch.tensor([0.,4.,8.])).tolist(),[0,1,2])
        old = sample(self.cache, self.space, params)
        self.cache["hallab_X"][[4,5,8]] = [[1,1,1,1],[1,0,0,0],[0,0,0,1]]
        new = sample(self.cache, self.space, params)
        for a,b in zip(old.rows,new.rows):
            left,right = DS.T.collate([a],old.inputs), DS.T.collate([b],new.inputs)
            for k in left:
                np.testing.assert_array_equal(left[k],right[k])
        nodes = []
        def hook(module, args):
            items = args[3:] if m == "M2" else args[1:2]
            nodes.append([x.detach().clone() for x in items if torch.is_tensor(x)])
        layer = net.encoder.learner if m == "M2" else net.encoder.gcn
        handle = layer.register_forward_pre_hook(hook)
        with patch.object(DS, "fit_loop", side_effect=AssertionError):
            before = DS.predict(net,old.rows,old.inputs)
            after = DS.predict(net,new.rows,new.inputs)
        handle.remove()
        self.assertEqual(len(nodes),4)
        self.assertFalse(net.training)
        for i in range(2):
            self.assertGreaterEqual(len(nodes[i]), 5 if m=="M2" else 1)
            for a,b in zip(nodes[i],nodes[i+2],strict=True):
                self.assertTrue(torch.equal(a,b))
            np.testing.assert_array_equal(before[i],after[i])
            self.assertEqual(before[i].shape,(i+1,3))
        permuted = DS.predict(net,old.rows[::-1],old.inputs)
        np.testing.assert_array_equal(permuted[0],before[1])
        left = p.score_archive(self.tmp/"left.npz",old,self.space,before)
        right = p.score_archive(self.tmp/"right.npz",new,self.space,after)
        self.assertTrue(np.all(left != right))
        for i in range(2):
            direct = np.square(self.space.to_clr(before[i])-old.truth[i]).mean()
            self.assertAlmostEqual(left[i],direct,places=5)
        with self.assertRaises(FileExistsError):
            p.score_archive(self.tmp/"left.npz",old,self.space,before)

    def test_m2_no_leak(self):
        self.invariant("M2",C.HMP2)

    def test_tpg_no_leak(self):
        self.invariant("TPG",C.HMP2_WIDE)

    def test_state_validation(self):
        f = self.tmp/"test.pt"
        state = {"a": torch.ones(3)}
        torch.save(state, f)
        w.load_checked(f,PT.state_digest(state),state)
        with self.assertRaises(ValueError):
            w.load_checked(f,"wrong",state)
        for val in (torch.ones(3,dtype=torch.float64),torch.ones(4),torch.full((3,),float("nan"))):
            bad = {"a":val}
            torch.save(bad,f)
            with self.assertRaises(ValueError):
                w.load_checked(f,PT.state_digest(bad),state)
        torch.save(dict(step=20,state=state),f)
        with self.assertRaises(ValueError):
            w.load_checked(f,[10,PT.state_digest(state)],state,True)

    def test_own_best_replay(self):
        record = dict(baseline_loss=2., covered_at=400, status="stopped", best_step=640,
                      best_normalised_loss=.5, updates=1280,
                      trace=[[t,1. if t>=640 else .1] for t in range(64,1281,64)])
        w.verify_selection(record,10)
        with self.assertRaises(ValueError):
            w.verify_selection(dict(record,best_step=704),10)
        with self.assertRaises(ValueError):
            w.verify_selection(dict(record,trace=record["trace"][1:]),10)

    def test_wrong_partner_or_context_rejected(self):
        k = p.frozen.module("core")
        net = M.make("M2",3,M.downstream_seeds("M2",0,0,0),C.patch_width(C.HMP2))
        state = net.encoder.state_dict()
        entry = {"manifest":"toy","wide":False}
        arm = "P1h15"
        folder = self.tmp/"own"/"pretrain"/"HMP2_M2_B_P1h15_0"
        folder.mkdir(parents=True)
        original = PT.folder_for(self.tmp,"HMP2","main","M2","B",0)/"audit.json"
        original.parent.mkdir(parents=True)
        orig = dict(variant="main",comparison="B",model="M2",repeat=0,sampling_seed=k.SEEDS[0],
                    transform=self.space.digest(),entry=entry,status="stopped",S=10,arms=["P2","P1"],
                    common_step=960,total_updates=1600,initial_sha256=["initial"]*2,
                    panel={"sha256":"toy"},parameters=M.parameter_counts(net))
        p.write(original,orig)
        recorded = dict(frozen_entry=entry,frozen_audit=p.sha(original),
                        environment=p.frozen.module("provenance").environment())
        p.write(folder/"entry.json",recorded)
        torch.save({"step":640,"state":state},folder/"encoder_own.pt")
        pa = dict(entry=recorded,cohort="HMP2",model="M2",arm=arm,comparison="B",task="P1",repeat=0,
                  context="matched",rate=.15,initial_sha256="initial",parameters=M.parameter_counts(net),
                  patch_width=C.patch_width(C.HMP2),transform=self.space.digest(),best_step=640,
                  frozen_common_step=960,frozen_total_updates=1600,panel_sha256="toy",status="stopped",
                  encoder=[640,PT.state_digest(state)],trace=[[t,1.] for t in range(64,1281,64)],
                  baseline_loss=2.,covered_at=400,updates=1280,best_normalised_loss=.5)
        p.write(folder/"audit.json",pa)
        with (patch.object(p.frozen,"ROOT",self.tmp),
              patch.object(w,"folder",return_value=self.tmp/"own"/"downstream"/"task")):
            args = ("M2",arm,0,self.space,C.HMP2,state,entry)
            w.verify_encoder(*args)
            with self.assertRaises(ValueError):
                w.verify_encoder(*args[:-1],{"manifest":"other"})
            with patch.object(w,"read",side_effect=lambda path:dict(pa,context="full") if path == folder/"audit.json" else p.read(path)):
                with self.assertRaises(ValueError):
                    w.verify_encoder(*args)

    def test_saved_weights_to_external_archive(self):
        # Two real architectures. Ten synthetic checkpoints in a temporary, reduced grid.
        cache = self.tmp/"toy.npz"
        np.savez(cache, hallab_w=np.r_[self.cache["hallab_w"],np.zeros(29)],
                 hallab_off=np.r_[self.cache["hallab_off"],np.arange(10,39)],
                 hallab_X=np.vstack((self.cache["hallab_X"],np.ones((29,4)))),
                 hallab_pid=np.array(["HallAB|Z","HallAB|A"]+[f"HallAB|x{i}" for i in range(29)]))
        with np.load(cache) as z:
            report = p.calendar(z)[1]
        d,x = np.array([0,14,100]),np.ones((3,4))
        cohort = {k:C.Person(k,"toy",{k:(d,x)}) for k in ("train","val","test")}
        contexts, index, keys = {}, {}, []
        def folder(m,a,r,f,s):
            return self.tmp/(m+a)
        for m,params in zip(p.MODELS,(C.HMP2,C.HMP2_WIDE)):
            local = p.External(params,cohort)
            local.roster = lambda r,f: (["val"],["train"],["test"])
            contexts[m] = local,self.space,None
            state = DS.Fold(local,self.space,0,0).network(m,0).state_dict()
            for a,tag in p.TAGS.items():
                src = folder(m,a,0,0,0)
                src.mkdir()
                p.write(src/"audit.json",{})
                fit,path = src/f"fit_{tag}_8.json",src/f"weights_{tag}_8.pt"
                p.write(fit,{})
                torch.save(state,path)
                keys.append((m,a,8,0,0,0))
                index[w.key_string(keys[-1])] = dict(state=PT.state_digest(state),audit=p.sha(src/"audit.json"),
                                                       file=p.sha(path),fit=p.sha(fit))
        out = self.tmp/"archives"
        out.mkdir()
        with (patch.object(w,"KEYS",keys),patch.object(w,"folder",folder),patch.object(w,"BUILT",cache),
              patch.object(w,"CACHE_SHA",p.sha(cache)),patch.object(DS,"execute",side_effect=AssertionError)):
            panel,scores = w.evaluate(contexts,index,report,out)
            self.assertEqual(len(panel.people),2)
            self.assertEqual(len(list(out.glob("*.npz"))),10)
            self.assertEqual(set(scores),set(keys))
            for i in (0,5):
                np.testing.assert_array_equal(scores[keys[i]],scores[keys[i+4]])
            path.write_bytes(b"damaged")
            with patch.object(DS,"predict",side_effect=AssertionError),self.assertRaises(ValueError):
                w.evaluate(contexts,index,report,out)

    def test_original_archive_axes_and_truth(self):
        z = sample(self.cache,self.space)
        people = {}
        for pid,d in zip(z.people,z.days):
            people[pid] = C.Person(pid,"toy",{pid:(d,np.tile([1.,2.,3.,4.],(len(d),1)))})
        cohort = p.External(C.HMP2,people)
        enc = C.encode(cohort,self.space,list(people.values()))
        fold = SimpleNamespace(cohort=cohort,test=lambda:(enc,z.rows))
        pred = {("Scratch",lv):[np.zeros_like(y) for y in z.truth] for lv in p.LEVELS}
        f = self.tmp/"predictions.npz"
        DS.archive(f,cohort,self.space,z.rows,enc,pred)
        audit = dict(archive_sha256=p.sha(f),targets=DS.target_record(f)[0])
        w.archived(self.tmp,audit,fold,self.space,"Scratch")
        enc[z.people[0]].Z[-1] += 1
        with self.assertRaises(ValueError):
            w.archived(self.tmp,audit,fold,self.space,"Scratch")
