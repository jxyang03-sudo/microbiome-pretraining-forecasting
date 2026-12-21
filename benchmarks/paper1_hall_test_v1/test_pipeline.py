"""End-to-end synthetic stage, storage and paired-statistic checks."""
import gzip
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import panel as p, weights as w, references as ref, run, summary as st, overlap
from .test_hall import Temporary, sample


def grid(n):
    vals = dict(Scratch=4., Ah15=2., As15=3., P2p=1., P1h15=1.)
    scores = {(m,a,l,r,f,s): np.full(n,vals[a]+r+f+s) for m,a,l,r,f,s in st.KEYS}
    refs = {"History Mean":{None:np.full(n,3.)}, "Last Observation":{None:np.full(n,2.)},
            "LME":{l:np.full((3,5,n),5.) for l in p.LEVELS},
            "pooled ridge":{l:np.full((3,5,n),2.) for l in p.LEVELS}}
    return scores, refs, n, dict.fromkeys(st.FAMILY,-1.)


class TestStats(unittest.TestCase):
    def test_grid_and_denominators(self):
        self.assertEqual(len(set(st.KEYS)),2250)
        self.assertEqual(len(set(st.FAMILY)),60)
        out = st.summarize(*grid(2))
        self.assertEqual(len(out["arm_errors"]),50)
        self.assertEqual(len(out["reference_contrasts"]),200)
        self.assertEqual(len(out["primary"]),60)
        self.assertEqual(out["arm_errors"][0]["mean"],8.)
        self.assertEqual(out["primary"][0]["relative_pct"],-12.5)
        self.assertEqual(out["reference_contrasts"][2]["relative_pct"],60.)
        self.assertEqual(out["direction_counts"]["zero"],10)
        json.dumps(out, allow_nan=False)

    def test_small_n(self):
        for n in (1,2,19):
            out = st.summarize(*grid(n))
            self.assertEqual(out["bh_family_size"],0)
            for row in out["primary"]:
                self.assertEqual("loo_range" in row, n>1)
                for name in ("p","q_bh","ci95","relative_ci95"):
                    self.assertNotIn(name,row)

    def test_inference_at_20(self):
        out = st.summarize(*grid(20))
        self.assertEqual(out["bh_family_size"],60)
        self.assertEqual(out["interval_counts"],dict(below=50,includes_zero=10))
        for row in out["primary"]:
            self.assertTrue(0 < row["p"] <= row["q_bh"] <= 1)
            if row["mean"] == 0:
                self.assertEqual((row["first_lower"],row["p"],row["q_bh"]),(0.,1.,1.))
        self.assertEqual(st.interval_class([0.,1.]),"includes_zero")
        self.assertEqual(st.interval_class([-1.,0.]),"includes_zero")

    def test_loo_ties_and_bootstrapped_ratios(self):
        idx = np.array([[0,1,2],[0,0,0],[2,2,2]])
        got = st.estimates([-2.,0.,1.],idx,[1.,3.,10.])
        self.assertEqual(got["loo_range"],[-1.,.5])
        self.assertFalse(got["loo_direction_stable"])
        self.assertEqual(got["first_lower"],1/3)
        np.testing.assert_allclose(got["relative_ci95"],np.percentile([-100/14,-200.,10.],[2.5,97.5]))
        zero = st.estimates([-1.,1.,0.],idx,[0.,0.,0.])
        self.assertIsNone(zero["relative_pct"])
        self.assertIsNone(zero["relative_ci95"])

    def test_missing_fold_or_bad_value(self):
        args = grid(3)
        args[0][st.KEYS[-1]][0] = np.nan
        with self.assertRaises(ValueError):
            st.summarize(*args)
        args[0].pop(st.KEYS[-1])
        with self.assertRaises(ValueError):
            st.summarize(*args)
        with self.assertRaises(ValueError):
            w.verify_inventory({})


class TestGate(Temporary):
    def test_chain_and_tamper(self):
        def dates(root,stage,dest,matrices):
            p.write(dest/"flow.json",dict(eligible=10))
            return ["flow.json"]
        with self.assertRaises(FileNotFoundError):
            run.run(self.tmp,"score",{},dates)
        run.run(self.tmp,"dates",{},dates)
        with self.assertRaises(FileExistsError):
            run.run(self.tmp,"dates",{},dates)
        (self.tmp/"dates"/"flow.json").write_text('{"eligible": 9}')
        with self.assertRaises(ValueError):
            run.run(self.tmp,"identity",{},dates)

    def test_empty_and_failure(self):
        with patch.object(p, "dates", return_value=dict(eligible=0)):
            run.run(self.tmp,"dates",{})
        with self.assertRaises(ValueError):
            run.run(self.tmp,"identity",{})
        def fail(*args):
            raise ValueError("private test ID")
        other = self.tmp/"other"
        with self.assertRaises(ValueError):
            run.run(other,"dates",{},fail)
        self.assertFalse((other/"dates"/"done.json").exists())
        self.assertNotIn("private test ID",(other/"dates"/"failure.json").read_text())

    def test_external_linear_closed_form(self):
        z = sample(self.cache,self.space)
        params = {}
        for lv in p.LEVELS:
            for r in range(3):
                for f in range(5):
                    key = f"{lv}|{r}|{f}|"
                    params["LME|"+key+"beta"] = np.zeros((2,3))
                    params["LME|"+key+"lam"] = np.ones(2)
                    params["pooled ridge|"+key+"mu"] = np.zeros(4)
                    params["pooled ridge|"+key+"sd"] = np.ones(4)
                    params["pooled ridge|"+key+"coef"] = np.tile([0.,1.,0.,0.,0.],(3,1))
        file = self.tmp/"params.npz"
        np.savez(file,**params)
        with patch.object(ref,"fit_one",side_effect=AssertionError):
            out = ref.external(z,self.space,file,p.sha(file))
        for lv in p.LEVELS:
            np.testing.assert_allclose(out["pooled ridge"][lv],np.tile(out["History Mean"][None],(3,5,1)))
            self.assertEqual(out["LME"][lv].shape,(3,5,2))
        with self.assertRaises(ValueError):
            ref.external(z,self.space,file,"wrong")

    def test_linear_matrix_gate(self):
        args = (self.tmp,"LME",8,0,1,["a"],[np.array([57])],["f"],np.array([[4.]]))
        file = self.tmp/"LME_8_0_1.npz"
        np.savez(file, people=["a"], features=["f"], day=[57], offsets=[0,1], level=8,r=0,f=1,
                 method="LME",pred=np.array([[4.]]))
        ref.check_matrix(*args)
        with self.assertRaises(ValueError):
            ref.check_matrix(*args[:-1],args[-1]+1e-8)
        with self.assertRaises(ValueError):
            ref.check_matrix(*args[:-2],["other"],args[-1])
        with self.assertRaises(ValueError):
            ref.close(1e-16,0.)

    def test_synthetic_full_chain(self):
        # The archive readers and remote fits are replaced. Production reporting and stage gates run unchanged.
        z = sample(self.cache,self.space)
        path = self.tmp/"cache.npz"
        np.savez(path,**self.cache)
        scores,refs,n,baseline = grid(2)
        def replay(cohort,space,scratch,file,matrices):
            np.savez(file,toy=[1.])
            return dict(parameters_sha256=p.sha(file),methods=dict.fromkeys(ref.METHODS,{}))
        with (patch.object(p,"BUILT",path), patch.object(p,"CACHE_SHA",p.sha(path)),
              patch.object(p,"dates",return_value=p.calendar(self.cache,2)[1]),
              patch.object(w,"version",return_value=(None,self.space,None)),
              patch.object(overlap,"screen",return_value={"pass":True}),
              patch.object(st,"internal",return_value=baseline),
              patch.object(w,"inventory",return_value=({"weights":{},"hmp2_replays":[0]*10},{})),
              patch.object(ref,"replay",side_effect=replay) as fit,
              patch.object(w,"evaluate",return_value=(z,scores)) as predict,
              patch.object(ref,"external",return_value=refs)):
            for stage in run.STAGES:
                run.run(self.tmp,stage,{})
            fit.assert_called_once()
            predict.assert_called_once()
            with self.assertRaises(FileExistsError):
                run.run(self.tmp,"score",{})
            predict.assert_called_once()
        path = self.tmp/"score"/"summary.json"
        self.assertEqual(p.read(path)["n_patients"],2)
        self.assertNotIn("HallAB|",path.read_text())
        self.assertEqual(p.read(path.parent/"done.json")["files"]["summary.json"],p.sha(path))

    def test_identity_screen(self):
        from benchmarks.hmp2_extpretrain_v2 import data_v2 as D
        F = p.frozen.module("freeze")
        meta, access, hmp = [self.tmp/v for v in ("metadata.tsv","acc.tsv","hmp.csv")]
        table = self.tmp/"species"
        table.mkdir()
        hids = [f"d{i}" for i in range(1628)]
        with gzip.open(table/(D.HMP2_STUDY+".tsv.gz"),"wt") as fh:
            fh.write("taxon\t"+"\t".join(hids)+"\n")
        hmp.write_text("External ID,Participant ID,data_type\n"+"".join(
            f"{sid},{i%130},metagenomics\n" for i,sid in enumerate(hids)))
        ids = [f"pool|{i}" for i in range(1709)]
        med = [f"{D.HMP2_STUDY}|{i}" for i in range(130)]
        person = SimpleNamespace(segments={"k":(np.array([0]),np.array([[1.,0.]]))})
        cohort = SimpleNamespace(features=["a","b"],train=set(ids[:1536]),val=set(ids[1536:]),
                                 pool=dict.fromkeys(ids,person),down=dict.fromkeys(med,person))
        hall = [f"HallAB|{i}" for i in range(31)]
        cache = dict(hmp2_X=np.tile([1.,0.],(130,1)),hallab_pid=np.array(hall),hallab_X=np.tile([0.,1.],(31,1)),
                     hallab_w=np.zeros(31),hallab_off=np.arange(32),species=np.array(cohort.features))
        def screen(hit):
            meta.write_text("study_name\tsubject_id\tsample_id\tbody_site\n"+
                "".join(f"pool\t{i}\tp{i}\tstool\n" for i in range(1709))+
                "".join(f"{D.HOLDOUT}\t{i}\th{i}\tstool\n" for i in range(31)))
            access.write_text("study_name\tsubject_id\tsample_id\tNCBI_accession\n"+
                f"{D.HOLDOUT}\t0\th0\tSRR10\npool\t1699\tp1699\t{hit}\n")
            with (patch.object(D,"CMD",self.tmp),patch.object(F,"ACCESSIONS",access),
                  patch.object(D,"HMP2_META",hmp),patch.object(overlap,"HMP_SHA",p.sha(hmp)),
                  patch.object(overlap,"META_SHA",p.sha(meta)),patch.object(overlap,"ACC_SHA",p.sha(access))):
                return overlap.screen(cohort,cache)
        self.assertTrue(screen("SRR11")["pass"])
        hit = screen("SRR10")
        self.assertFalse(hit["pass"])
        self.assertEqual(hit["groups"]["validation"]["shared_accessions"],1)
        cache["hmp2_X"] = np.vstack((cache["hmp2_X"],[0.,1.]))
        self.assertFalse(screen("SRR11")["pass"])
        cache["hmp2_X"] = cache["hmp2_X"][:-1]
        cache["hallab_X"][0] = [1.,0.]
        self.assertFalse(screen("SRR11")["pass"])
