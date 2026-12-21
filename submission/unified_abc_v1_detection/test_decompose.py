"""Tests of the detection-status decomposition. Synthetic data only; archives are written by the frozen `downstream.archive`."""
import copy
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
import numpy as np  # noqa: E402

from submission.unified_abc_v1 import common as C  # noqa: E402
from . import decompose as D  # noqa: E402

stats, DS, K, M, CO, accept, synthetic = (C.module(x) for x in ("stats", "downstream", "core", "models", "cohorts", "accept", "synthetic"))


def with_zeros(params, seed):
    """A synthetic cohort whose downstream compositions hold genuine zeros, so that all four classes occur."""
    cohort = synthetic.make(params, seed=seed)
    space, _ = synthetic.encoded(cohort)
    rng = np.random.default_rng([91, seed])
    for p in cohort.down.values():
        (sid, (days, x)), = p.segments.items()
        x = np.where(rng.random(x.shape) < 0.35, 0.0, x)
        x[:, 0] = np.maximum(x[:, 0], 1e-3)
        p.segments = {sid: (days, x / x.sum(1, keepdims=True))}
    return cohort, space


class FakeContext:
    """The parts of the frozen `stats.Context` the decomposition uses."""
    world = None

    def __init__(self, root):
        self.root = Path(root)
        self.cohort = {c: v[0] for c, v in FakeContext.world.items()}
        self.space = {c: v[1] for c, v in FakeContext.world.items()}

    def sheet(self, cohort, r, f):
        return accept.sheet(self.cohort[cohort], self.space[cohort], r, f)

    def check_complete(self):
        pass


def fake_load(context, cohort, model, r, f, kind):
    folder = DS.folder_for(context.root, cohort, model, r, f, kind)
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    if audit["archive_sha256"] != D.sha((folder / "predictions.npz").read_bytes()):
        raise ValueError("Prediction archive changed")
    return audit, DS.recompute(folder / "predictions.npz"), DS.target_record(folder / "predictions.npz")[1]


def kinds(cohort, s):
    return [f"scratch_{s}"] + [f"main_{c}_{s}" for c in K.COMPARISONS] + ([f"nonewborn_{c}_{s}" for c in "AB"] if cohort == "HMP2" else [])


def source_of(kind):
    part = kind.split("_")
    return (None, None) if part[0] == "scratch" else (part[0], part[1])


def build_run(root, world):
    """All 900 tasks: real archives with random forecasts near the truth, and the audit fields `Results.add` reads."""
    for cohort, (co, space) in world.items():
        for r in range(3):
            for f in range(5):
                fold = DS.Fold(co, space, r, f)
                enc, rows = fold.test()
                target = accept.sheet(co, space, r, f)[0]
                for model in M.MODELS:
                    for s in range(3):
                        for kind in kinds(cohort, s):
                            rng = np.random.default_rng([int(D.sha(f"{cohort}{model}{r}{f}{kind}".encode())[:8], 16)])
                            fits, preds = {}, {}
                            for key in sorted(DS.expected_fits(*source_of(kind), stats.LEVELS[cohort])):
                                tag, level = key.split("|")
                                preds[tag, level] = [enc[x["pid"]].Z[x["query"]] + rng.normal(0, 0.8, (len(x["query"]), space.width))
                                                     for x in rows]
                                fits[key] = {"repeat": s, "best_update": 1, "updates": 2, "at_limit": False, "encoder_lr_ratio": 1.0,
                                             "seconds": 1.0, "roster_sha256": f"{r}{f}{level}", "validation_sha256": "v",
                                             "head_init_sha256": f"{model}{r}{f}{s}"}
                            folder = DS.folder_for(root, cohort, model, r, f, kind)
                            folder.mkdir(parents=True)
                            DS.archive(folder / "predictions.npz", co, space, rows, enc, preds)
                            audit = {"cohort": cohort, "model": model, "r": r, "f": f, "repeat": s, "kind": kind, "fits": fits,
                                     "fingerprint": f"{r}{f}", "transform": space.digest(), "entry": {"m": model}, "targets": target,
                                     "archive_sha256": D.sha((folder / "predictions.npz").read_bytes())}
                            (folder / "audit.json").write_text(json.dumps(audit), encoding="utf-8")


def oracle(root, world):
    """The same quantities by another route: per patient by name and day, detection straight from the inputs, plain loops."""
    out = {}
    for cohort, (co, space) in world.items():
        cells, contrib, base = {}, {}, {}
        for model in M.MODELS:
            for r in range(3):
                for f in range(5):
                    for s in range(3):
                        for kind in kinds(cohort, s):
                            a = np.load(DS.folder_for(root, cohort, model, r, f, kind) / "predictions.npz")
                            for i, pid in enumerate(str(p) for p in a["people"]):
                                (days, x), = co.down[pid].segments.values()
                                y = space.compose(x)
                                hist, targ = co.history_index(days), co.target_index(days)
                                ref = y[hist[-1]] > 0
                                rows = np.flatnonzero(a["row_person"] == i)
                                assert [int(d) for d in a["row_day"][rows]] == [int(d) for d in days[targ]]
                                code = np.array([[2 * int(ref[j]) + int(y[v, j] > 0) for j in range(space.width)] for v in targ])
                                cells[pid] = [float(np.mean(code == k)) for k in range(4)]
                                truth = a["truth_clr"][rows].astype(float)
                                if (r, pid) not in base:
                                    h = a["history_clr"][a["history_person"] == i].astype(float)
                                    for name, g in (("last_observation", h[-1]), ("history_mean", h.mean(0))):
                                        e = (g - truth) ** 2
                                        base.setdefault(name, {}).setdefault(pid, {})[r] = [float(e[code == k].sum() / e.size) for k in range(4)]
                                    base[r, pid] = True
                                for name in a.files:
                                    if name.startswith("pred|") and (name.split("|")[1] == "Scratch" or name.split("|")[1].count(".") == 1):
                                        _, tag, level = name.split("|")
                                        e = (a[name][rows].astype(float) - truth) ** 2
                                        contrib.setdefault((model, tag, int(level)), {}).setdefault(pid, {}).setdefault(r, {})[s] = \
                                            [float(e[code == k].sum() / e.size) for k in range(4)]
        avg = lambda by_r: np.mean([np.mean(list(by_s.values()), axis=0) for by_s in by_r.values()], axis=0)  # noqa: E731
        out[cohort] = {"cells": np.mean([cells[p] for p in sorted(cells)], axis=0),
                       "absolute": {k: np.mean([avg(v[p]) for p in sorted(v)], axis=0) for k, v in contrib.items()},
                       "per_patient": contrib,
                       "baselines": {n: np.mean([np.mean(list(v[p].values()), axis=0) for p in sorted(v)], axis=0)
                                     for n, v in base.items() if isinstance(n, str)}}
    return out


class Units(unittest.TestCase):
    def test_split_adds_up_and_leaves_empty_classes_at_zero(self):
        err = np.array([[1., 2., 3.], [4., 5., 6.]])
        code = np.array([[0, 0, 3], [3, 1, 3]])
        v = D.split(err, code)
        np.testing.assert_allclose(v, [3 / 6, 5 / 6, 0, 13 / 6])
        self.assertAlmostEqual(v.sum(), err.mean())
        np.testing.assert_allclose(D.share(code), [2 / 6, 1 / 6, 0, 3 / 6])
        self.assertEqual(D.within(v, D.share(code))[2], None)

    def test_the_reference_is_the_last_history_visit(self):
        a = {"people": np.array(["p", "q"]), "history_person": np.array([0, 0, 1, 1, 1]), "history_day": np.array([0, 9, 1, 2, 5]),
             "row_person": np.array([0, 1, 1])}
        before = np.array([[1, 1], [0, 1], [1, 1], [1, 1], [0, 0]], bool)        # rows 1 (p) and 4 (q) are the last ones
        seen = np.array([[1, 0], [1, 0], [0, 1]], bool)
        np.testing.assert_array_equal(D.classes(a, seen, before), [[1, 2], [1, 0], [0, 1]])

    def test_unordered_or_mismatched_histories_are_refused(self):
        a = {"people": np.array(["p"]), "history_person": np.array([0, 0]), "history_day": np.array([5, 1]), "row_person": np.array([0])}
        with self.assertRaisesRegex(ValueError, "ordered history"):
            D.classes(a, np.zeros((1, 2), bool), np.zeros((2, 2), bool))
        a["history_day"] = np.array([1, 5])
        with self.assertRaisesRegex(ValueError, "not those of the frozen inputs"):
            D.classes(a, np.zeros((1, 2), bool), np.zeros((3, 2), bool))

    def test_detection_equals_the_frozen_sheet_and_keeps_genuine_zeros(self):
        for params in (CO.HMP2, CO.MSK):
            cohort, space = with_zeros(params, 5)
            for r, f in ((0, 0), (2, 4)):
                got, want = D.detection(cohort, space, r, f), accept.sheet(cohort, space, r, f)
                self.assertEqual(got[0], want[0])
                np.testing.assert_array_equal(got[1], want[1])
                np.testing.assert_array_equal(got[2], want[2])
                self.assertTrue(0 < got[3].mean() < 1 and 0 < got[4].mean() < 1)
                self.assertTrue(np.all(np.isfinite(got[1][~got[3]])))                   # not detected is still a CLR value
                pid = cohort.roster(r, f)[2][0]
                (days, x), = cohort.down[pid].segments.values()
                np.testing.assert_array_equal(got[3][:len(cohort.target_index(days))], space.compose(x)[cohort.target_index(days)] > 0)


class Run(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.root = Path(cls.dir.name) / "run"
        cls.world = {"HMP2": with_zeros(CO.HMP2, 1), "MSK": with_zeros(CO.MSK, 2)}
        build_run(cls.root, cls.world)
        cls.truth = oracle(cls.root, cls.world)
        cls.reference = {c: {n: float(v.sum()) for n, v in cls.truth[c]["baselines"].items()} for c in cls.world}

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def setUp(self):
        FakeContext.world = self.world
        self.out = Path(self.dir.name) / "out" / f"{self._testMethodName}.json"
        for p in (mock.patch.object(stats, "Context", FakeContext), mock.patch.object(stats, "load", fake_load),
                  mock.patch.object(D, "BASELINE_REFERENCE", self.reference)):
            p.start()
            self.addCleanup(p.stop)

    def run_once(self):
        with redirect_stdout(io.StringIO()):
            D.run(self.root, self.out)
        return json.loads(self.out.read_text(encoding="utf-8"))

    def test_numbers_equal_an_independent_computation(self):
        value = self.run_once()
        for cohort in self.world:
            got, want = value["cohorts"][cohort], self.truth[cohort]
            np.testing.assert_allclose(got["cell_share"], want["cells"], rtol=1e-12)
            self.assertTrue(all(x > 0 for x in got["cell_share"]))
            self.assertAlmostEqual(sum(got["cell_share"]), 1.0)
            for name, v in want["baselines"].items():
                np.testing.assert_allclose(got["baselines"][name]["contribution"], v, rtol=1e-12)
                np.testing.assert_allclose(got["baselines"][name]["within_class_mse"], np.divide(v, want["cells"]), rtol=1e-12)
            for model in M.MODELS:
                for level in stats.LEVELS[cohort]:
                    cell = got["models"][model][str(level)]
                    self.assertEqual(set(cell["absolute"]), {"Scratch", "A.linked", "A.single", "B.P2", "B.P1", "C.linked", "C.single"})
                    for tag, x in cell["absolute"].items():
                        np.testing.assert_allclose(x["contribution"], want["absolute"][model, tag, level], rtol=1e-12)
                        np.testing.assert_allclose(x["within_class_mse"], np.divide(want["absolute"][model, tag, level], want["cells"]),
                                                   rtol=1e-12)
                        self.assertAlmostEqual(sum(x["contribution"]), x["total"])
                    self.assertEqual(len(cell["differences"]), 9)
                    for d in cell["differences"]:
                        a, b = (stats.tag(d["comparison"], t) for t in (d["first"], d["second"]))
                        np.testing.assert_allclose(d["components"], np.subtract(want["absolute"][model, a, level],
                                                                                want["absolute"][model, b, level]), atol=1e-12)
                        self.assertLess(abs(sum(d["components"]) - d["mean_difference"]), 1e-9)

    def test_direction_of_b_is_p2_minus_p1(self):
        value = self.run_once()
        firsts = [(d["first"], d["second"]) for d in value["cohorts"]["HMP2"]["models"]["M2"]["8"]["differences"] if d["comparison"] == "B"]
        self.assertEqual(firsts, [("P2", "Scratch"), ("P1", "Scratch"), ("P2", "P1")])

    def test_no_patient_and_no_sensitivity_arm_in_the_output(self):
        text = self.run_once()
        raw = json.dumps(text)
        pids = {p for c in self.world.values() for p in c[0].down}
        self.assertFalse(any(p in raw for p in pids))
        self.assertNotIn(".own", raw)
        self.assertNotIn("nonewborn", raw)

    def test_an_existing_output_or_one_in_the_run_folder_is_refused(self):
        self.run_once()
        before = self.out.read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_once()
        self.assertEqual(self.out.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "run folder"):
            D.run(self.root, self.root / "x.json")

    def test_a_baseline_off_its_reference_is_refused(self):
        bad = copy.deepcopy(self.reference)
        bad["MSK"]["history_mean"] *= 1 + 2e-4
        with mock.patch.object(D, "BASELINE_REFERENCE", bad), self.assertRaisesRegex(ValueError, "history_mean baseline"):
            self.run_once()
        self.assertFalse(self.out.exists())
        bad["MSK"]["history_mean"] = self.reference["MSK"]["history_mean"] * (1 + 0.5e-4)       # within 1e-4 x (1 + value)
        with mock.patch.object(D, "BASELINE_REFERENCE", bad):
            self.run_once()

    def test_classes_that_do_not_add_up_are_refused(self):
        real = D.split
        with mock.patch.object(D, "split", lambda e, c: real(e, c) * np.array([1, 1, 1, 1 + 1e-7])), \
                self.assertRaisesRegex(ValueError, "add up to the patient MSE$"):              # caught per patient, not later
            self.run_once()
        self.assertFalse(self.out.exists())

    def test_components_that_miss_the_main_difference_are_refused(self):
        real = stats.paired

        def paired(*a):
            return {p: {k: v + 1e-6 for k, v in rows.items()} for p, rows in real(*a).items()}
        with mock.patch.object(stats, "paired", paired), self.assertRaisesRegex(ValueError, "difference of the main analysis"):
            self.run_once()
        self.assertFalse(self.out.exists())

    def test_an_existing_output_is_refused_before_anything_is_read(self):
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.out.write_text("x")
        with mock.patch.object(D, "collect", side_effect=AssertionError("read")), self.assertRaises(FileExistsError):
            D.run(self.root, self.out)
        self.assertEqual(self.out.read_text(), "x")

    def leftovers(self):
        return sorted(p.name for p in self.out.parent.glob(f"{self.out.name}.*"))

    def test_an_output_published_by_another_run_meanwhile_is_kept(self):
        real = D.summarise

        def late(*a):
            value = real(*a)
            self.out.parent.mkdir(parents=True, exist_ok=True)
            self.out.write_bytes(b"other run")                 # after the early check, before publication
            return value
        with mock.patch.object(D, "summarise", late), self.assertRaises(FileExistsError):
            self.run_once()
        self.assertEqual(self.out.read_bytes(), b"other run")
        self.assertEqual(self.leftovers(), [])

    def test_simultaneous_publications_leave_exactly_one_whole_file(self):
        self.out.parent.mkdir(parents=True, exist_ok=True)
        for trial in range(20):
            out = self.out.with_name(f"race_{trial}.json")
            gate, result = threading.Barrier(2), {}

            def go(name, data):
                gate.wait()
                try:
                    D.publish(out, data)
                    result[name] = "published"
                except FileExistsError:
                    result[name] = "refused"
            data = {"a": b"a" * 200000, "b": b"b" * 200000}
            threads = [threading.Thread(target=go, args=(n, d)) for n, d in data.items()]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(sorted(result.values()), ["published", "refused"])
            winner = [n for n, v in result.items() if v == "published"][0]
            self.assertEqual(out.read_bytes(), data[winner])
            self.assertEqual(sorted(p.name for p in out.parent.glob(f"{out.name}.*")), [])

    def test_a_failed_publication_leaves_nothing(self):
        for name in ("link", "fsync"):                      # failure while linking, and while writing the temporary file
            with mock.patch.object(D.os, name, side_effect=OSError(name)), self.assertRaisesRegex(OSError, name):
                self.run_once()
            self.assertFalse(self.out.exists())
            self.assertEqual(self.leftovers(), [])

        class ClosingFails:
            def __init__(self, f):
                self.f = f

            def __getattr__(self, name):
                return getattr(self.f, name)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.f.close()
                raise OSError("close")
        with mock.patch.object(D, "open", lambda *a: ClosingFails(open(*a)), create=True), self.assertRaisesRegex(OSError, "close"):
            self.run_once()
        self.assertFalse(self.out.exists())
        self.assertEqual(self.leftovers(), [])

    def test_a_failed_cleanup_says_whether_the_output_was_published(self):
        real = Path.unlink

        def stuck(path, *a, **k):
            if path.name.endswith(".tmp"):
                raise OSError("busy")
            return real(path, *a, **k)
        err = io.StringIO()
        with mock.patch.object(Path, "unlink", stuck), mock.patch("sys.stderr", err):
            value = self.run_once()
        self.assertEqual(value["note"], D.NOTE)                                  # the valid output stays
        self.assertIn("Output published; the temporary file", err.getvalue())
        for p in self.out.parent.glob(f"{self.out.name}.*.tmp"):
            p.unlink()
        err = io.StringIO()
        with mock.patch.object(Path, "unlink", stuck), mock.patch("sys.stderr", err), self.assertRaises(FileExistsError):
            self.run_once()                                                      # the output exists now: refused early
        out2 = self.out.with_name("second.json")
        with mock.patch.object(Path, "unlink", stuck), mock.patch("sys.stderr", err), \
                mock.patch.object(D.os, "link", side_effect=OSError("no link")), self.assertRaisesRegex(OSError, "no link"):
            D.publish(out2, b"x")
        self.assertIn("Nothing published; the temporary file", err.getvalue())
        self.assertFalse(out2.exists())
        for p in self.out.parent.glob("second.json.*.tmp"):
            p.unlink()

    def test_the_baselines_come_from_m2_scratch_seed_0(self):
        """Other archives of the fold pass the frozen checks within tolerance but need not be bitwise equal."""
        changed = []
        try:
            for model, kind in (("TPG", "main_C_2"), ("M2", "scratch_1"), ("TPG", "scratch_0")):
                path = DS.folder_for(self.root, "MSK", model, 0, 0, kind) / "predictions.npz"
                audit_path = path.parent / "audit.json"
                changed.append((path, path.read_bytes(), audit_path, audit_path.read_text()))
                a = dict(np.load(path))
                sign = np.where(np.arange(a["history_clr"].size) % 2, 1.0, -1.0).reshape(a["history_clr"].shape)
                a["history_clr"] = (a["history_clr"] + 5e-5 * sign).astype(np.float32)
                with open(path, "wb") as f:
                    np.savez_compressed(f, **a)
                audit = json.loads(audit_path.read_text())
                audit["archive_sha256"] = D.sha(path.read_bytes())
                audit_path.write_text(json.dumps(audit))
            value = self.run_once()
        finally:
            for path, data, audit_path, text in changed:
                path.write_bytes(data)
                audit_path.write_text(text)
        for name, v in self.truth["MSK"]["baselines"].items():
            np.testing.assert_allclose(value["cohorts"]["MSK"]["baselines"][name]["contribution"], v, rtol=1e-12)

    def test_wrong_detection_is_refused(self):
        real = D.detection

        def shifted(cohort, space, r, f):
            g = list(real(cohort, space, r, f))
            g[1] = g[1][::-1].copy()
            return tuple(g)
        with mock.patch.object(D, "detection", shifted), self.assertRaisesRegex(ValueError, "rebuilt cells"):
            self.run_once()

    def test_a_changed_archive_or_feature_order_is_refused(self):
        path = DS.folder_for(self.root, "MSK", "TPG", 2, 4, "main_C_2") / "predictions.npz"
        keep = path.read_bytes()
        try:
            real = fake_load

            def swap(context, *a):
                out = real(context, *a)
                if a == ("MSK", "TPG", 2, 4, "main_C_2"):
                    path.write_bytes(keep + b"x")
                return out
            with mock.patch.object(stats, "load", swap), self.assertRaisesRegex(ValueError, "changed while it was read"):
                self.run_once()
            path.write_bytes(keep)
            a = dict(np.load(path))
            a["features"] = a["features"][::-1].copy()
            with open(path, "wb") as f:
                np.savez_compressed(f, **a)
            audit_path = path.parent / "audit.json"
            audit = json.loads(audit_path.read_text())
            old = audit["archive_sha256"]
            audit["archive_sha256"] = D.sha(path.read_bytes())
            audit_path.write_text(json.dumps(audit))
            with self.assertRaisesRegex(ValueError, "features or targets"):
                self.run_once()
            audit["archive_sha256"] = old
            audit_path.write_text(json.dumps(audit))
        finally:
            path.write_bytes(keep)
        self.assertFalse(self.out.exists())

    def test_incomplete_results_are_refused(self):
        real = stats.Results.check

        def check(res):
            res.scratch.clear()
            real(res)
        with mock.patch.object(stats.Results, "check", check), self.assertRaises((ValueError, KeyError)):
            self.run_once()
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
