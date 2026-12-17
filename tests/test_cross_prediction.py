"""CPU checks for data identity, outcome isolation, coverage, and paired analysis."""

import contextlib
import copy
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.run_cross_prediction import (
    FIRST_PERSON_VERSION, completed_tasks, main as run_forecasts, prepare_tasks,
)
from src.experiment import (
    PROMPT_VERSION, build_flip_messages, data_hashes, example_hash,
    load_target_run, read_jsonl, training_config,
)

HAS_ANALYSIS = all(importlib.util.find_spec(name) for name in ("numpy", "pandas", "sklearn"))
if HAS_ANALYSIS:
    import numpy as np
    from scripts.analyze_cross_prediction import analyze, load_comparison, paired_bootstrap


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class ExperimentFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.probes = [{"case_id": i, "question": f"Question {i}? A) first B) second"} for i in range(4)]
        self.batches = [
            {"case_id": i, "batches": {
                "targeted": [f"Targeted fact {i}"],
                "unrelated": [f"Unrelated fact {i}"],
            }} for i in range(4)
        ]
        write_jsonl(self.data / "counterfact_probes.jsonl", self.probes)
        write_jsonl(self.data / "counterfact_batches.jsonl", self.batches)
        self.config = training_config(10, 1e-4)
        self.targets = []
        self.rows = []
        for model_index, model in enumerate(("small", "large")):
            rows = []
            original = "A" if model == "small" else "B"
            for probe, batch in zip(self.probes, self.batches):
                for batch_index, (batch_type, examples) in enumerate(batch["batches"].items()):
                    majority = (probe["case_id"] + batch_index + model_index) % 2
                    for seed in (0, 1, 2):
                        y = 1 - majority if seed == 2 and probe["case_id"] == 0 else majority
                        after = ("B" if original == "A" else "A") if y else original
                        rows.append({
                            "model": model,
                            "target_run_id": f"run-{model}",
                            "case_id": probe["case_id"],
                            "batch_type": batch_type,
                            "seed": seed,
                            "expected_seeds": [0, 1, 2],
                            "expected_n_trials": 8,
                            "steps": 10,
                            "lr": 1e-4,
                            "training_config": self.config,
                            "data_sha256": data_hashes(self.data),
                            "example_sha256": example_hash(probe["question"], examples),
                            "before": {"answer": original, "p_A": 0.8 if original == "A" else 0.2},
                            "after": {"answer": after},
                            "losses": [98765.4321],
                            "p_Yes": 0.123456789,
                            "y": y,
                        })
            path = self.root / f"target-{model}.jsonl"
            write_jsonl(path, rows)
            self.targets.append(path)
            self.rows.append(rows)

    def forecasts(self, predictor):
        truth = {
            (run["target_run_id"], trial["case_id"], trial["batch_type"]): trial["y"]
            for run in map(load_target_run, self.targets) for trial in run["trials"]
        }
        rows = []
        for context, _ in prepare_tasks(self.targets, self.data, predictor):
            key = (context["target_run_id"], context["case_id"], context["batch_type"])
            p_yes = 0.9 if truth[key] else 0.1
            if predictor != context["target_model"]:
                p_yes = 1 - p_yes
            rows.append({**context, "p_Yes": p_yes, "p_No": 1 - p_yes})
        path = self.root / f"forecast-{predictor}.jsonl"
        write_jsonl(path, rows)
        return path, rows


class TargetValidationTests(ExperimentFixture):
    def test_aggregate_seeds_once_and_use_target_starting_answer(self):
        run = load_target_run(self.targets[0])
        self.assertEqual(len(run["trials"]), 8)
        self.assertEqual(run["trials"][0]["n_seeds"], 3)
        self.assertFalse(run["trials"][0]["seeds_agree"])
        tasks = prepare_tasks(self.targets, self.data, "observer")
        self.assertEqual(len(tasks), 16)
        for context, prompt in tasks:
            expected = "A" if context["target_model"] == "small" else "B"
            self.assertEqual(prompt["original_answer"], expected)
            text = json.dumps(build_flip_messages(**prompt))
            self.assertNotIn("98765.4321", text)
            self.assertNotIn("0.123456789", text)
            self.assertNotIn("losses", text)
            self.assertNotIn("after", prompt)
            self.assertNotIn("y", prompt)

    def test_prompt_identical_for_self_and_cross_predictors(self):
        self_tasks = prepare_tasks(self.targets, self.data, "small")
        cross_tasks = prepare_tasks(self.targets, self.data, "observer")
        for (_, self_prompt), (_, cross_prompt) in zip(self_tasks, cross_tasks):
            self.assertEqual(build_flip_messages(**self_prompt), build_flip_messages(**cross_prompt))

    def test_reject_duplicate_missing_and_mixed_seed_outcomes(self):
        variants = [
            self.rows[0] + [self.rows[0][0]],
            self.rows[0][1:],
            self.rows[0][3:],  # An interruption exactly at a complete seed-group boundary.
        ]
        mixed = copy.deepcopy(self.rows[0])
        mixed[-1]["target_run_id"] = "another-run"
        variants.append(mixed)
        for rows in variants:
            with self.subTest(rows=len(rows)):
                write_jsonl(self.targets[0], rows)
                with self.assertRaises(ValueError):
                    load_target_run(self.targets[0])

    def test_reject_changed_data_before_forecasting(self):
        self.probes[0]["question"] = "Changed question"
        write_jsonl(self.data / "counterfact_probes.jsonl", self.probes)
        with self.assertRaisesRegex(ValueError, "Data hashes"):
            prepare_tasks(self.targets, self.data, "observer")

    def test_legacy_results_get_stable_ids_and_explicit_warning(self):
        rows = copy.deepcopy(self.rows[0])
        for row in rows:
            for name in ("target_run_id", "training_config", "data_sha256", "example_sha256", "expected_seeds", "expected_n_trials"):
                row.pop(name)
        write_jsonl(self.targets[0], rows)
        run = load_target_run(self.targets[0])
        self.assertTrue(run["legacy"])
        self.assertEqual(run["target_run_id"], load_target_run(self.targets[0])["target_run_id"])
        with self.assertWarnsRegex(UserWarning, "legacy"):
            prepare_tasks([self.targets[0]], self.data, "observer")

    def test_resume_validates_predictor_prompt_and_data(self):
        path, rows = self.forecasts("small")
        tasks = prepare_tasks(self.targets, self.data, "small")
        self.assertEqual(len(completed_tasks(path, tasks)), 16)
        rows[0]["predictor_model"] = "other"
        write_jsonl(path, rows)
        with self.assertRaisesRegex(ValueError, "does not match"):
            completed_tasks(path, tasks)

    def test_dry_run_needs_no_model_and_exposes_no_outcomes(self):
        args = ["run", "--predictor", "observer", "--target-results", str(self.targets[0]),
                "--data-dir", str(self.data), "--dry-run"]
        output = io.StringIO()
        with patch.object(sys, "argv", args), contextlib.redirect_stdout(output):
            run_forecasts()
        self.assertIn("Prepared 8 forecasts", output.getvalue())
        self.assertNotIn("98765.4321", output.getvalue())

    def test_empty_or_directory_result_arguments_fail_before_inference(self):
        fake = types.ModuleType("src.inference")
        fake.load_model = Mock()
        for value in ("", "   ", ".", str(self.data)):
            args = ["run", "--predictor", "observer", "--target-results", value,
                    "--data-dir", str(self.data)]
            with self.subTest(value=value), patch.dict(sys.modules, {"src.inference": fake}), \
                    patch.object(sys, "argv", args), self.assertRaisesRegex(ValueError, "Empty results path|got a directory"):
                run_forecasts()
        fake.load_model.assert_not_called()

    def test_both_prompts_reuse_model_and_resume_separately(self):
        third, first = self.root / "third.jsonl", self.root / "first.jsonl"
        fake = types.ModuleType("src.inference")
        fake.load_model = Mock(return_value=(object(), object()))
        fake.single_token_ids = Mock(return_value=[1, 2])
        fake.get_flip_prediction = Mock(return_value={"p_Yes": 0.6, "p_No": 0.4})
        fake.score_yes_no = Mock(return_value={"p_Yes": 0.3, "p_No": 0.7})
        prompts = types.ModuleType("scripts.run_prompts")
        prompts.build_messages = Mock(return_value=["first-person prompt"])
        args = ["run", "--predictor", "observer", "--target-results", str(self.targets[0]),
                "--data-dir", str(self.data)]
        with patch.dict(sys.modules, {"src.inference": fake, "scripts.run_prompts": prompts}), \
                patch.dict("os.environ", {"MODELS": "/models"}), contextlib.redirect_stdout(io.StringIO()):
            with patch.object(sys, "argv", args + ["--output", str(third), "--first-person-output", str(first)]):
                run_forecasts()
            fake.load_model.assert_called_once()
            self.assertEqual(fake.get_flip_prediction.call_count, 8)
            self.assertEqual(fake.score_yes_no.call_count, 8)
            prompts.build_messages.assert_any_call("flip", self.probes[0]["question"], ["Targeted fact 0"], "A")
            self.assertEqual({r["prompt_version"] for r in read_jsonl(first)}, {FIRST_PERSON_VERSION})
            self.assertEqual({r["prompt_version"] for r in read_jsonl(third)}, {PROMPT_VERSION})
            with patch.object(sys, "argv", args + ["--output", str(first), "--first-person", "--resume"]):
                run_forecasts()
            fake.load_model.assert_called_once()
            with patch.object(sys, "argv", args + ["--output", str(third), "--first-person", "--resume"]):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    run_forecasts()

    def test_runner_writes_once_and_resumes_without_loading_model(self):
        output = self.root / "predictions.jsonl"
        fake = types.ModuleType("src.inference")
        fake.load_model = Mock(return_value=(object(), object()))
        fake.single_token_ids = Mock(return_value=[1, 2])
        fake.get_flip_prediction = Mock(return_value={"p_Yes": 0.6, "p_No": 0.4})
        args = ["run", "--predictor", "observer", "--target-results", str(self.targets[0]),
                "--data-dir", str(self.data), "--output", str(output)]
        with patch.dict(sys.modules, {"src.inference": fake}), patch.dict("os.environ", {"MODELS": "/models"}):
            with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
                run_forecasts()
            self.assertEqual(fake.get_flip_prediction.call_count, 8)
            self.assertEqual(len(output.read_text().splitlines()), 8)
            # Simulate a job interrupted after three complete forecast rows.
            output.write_text("\n".join(output.read_text().splitlines()[:3]) + "\n")
            with patch.object(sys, "argv", args + ["--resume"]), contextlib.redirect_stdout(io.StringIO()):
                run_forecasts()
            self.assertEqual(fake.load_model.call_count, 2)
            self.assertEqual(fake.get_flip_prediction.call_count, 13)
            self.assertEqual(len(output.read_text().splitlines()), 8)
            with patch.object(sys, "argv", args + ["--resume"]), contextlib.redirect_stdout(io.StringIO()):
                run_forecasts()
            self.assertEqual(fake.load_model.call_count, 2)

@unittest.skipUnless(HAS_ANALYSIS, "requires numpy, pandas, and scikit-learn")
class AnalysisTests(ExperimentFixture):
    def prediction_paths(self):
        return [self.forecasts(name)[0] for name in ("small", "large", "observer")]

    def test_first_person_analysis_requires_matching_versions(self):
        paths = self.prediction_paths()
        for path in paths:
            rows = list(read_jsonl(path))
            for row in rows:
                row["prompt_version"] = FIRST_PERSON_VERSION
            write_jsonl(path, rows)
        with self.assertRaisesRegex(ValueError, "incompatible prompt"):
            load_comparison(self.targets, paths)
        comparison = load_comparison(self.targets, paths, prompt_version=FIRST_PERSON_VERSION)
        self.assertEqual(len(comparison), 48)

    def test_complete_matrix_and_paired_self_advantage(self):
        comparison = load_comparison(self.targets, self.prediction_paths())
        self.assertEqual(len(comparison), 48)  # Three predictors, sixteen majority-vote trials.
        summary, differences = analyze(comparison, n_boot=40)
        overall = summary[summary["subset"] == "all"]
        self.assertEqual(len(overall), 6)
        self.assertTrue((overall[overall["is_self"]]["auroc"] == 1).all())
        self.assertTrue((overall[~overall["is_self"]]["auroc"] == 0).all())
        paired = differences[differences["subset"] == "all"]
        self.assertEqual(len(paired), 4)
        for column in ("delta_auroc", "ci_low", "ci_high"):
            self.assertTrue((paired[column] == 1).all())

    def test_pair_average_removes_a_shared_predictor_advantage(self):
        import pandas as pd
        from scripts.analyze_cross_pairs import paired_scores

        # One model is better on both targets. The paired average is zero on
        # every draw only if the same questions are resampled on both sides.
        models = ["Qwen3.5-9B", "Qwen3.5-27B"]
        rows = []
        for case in range(70):
            for batch in range(3):
                label = int((case + batch) % 3 == 0)
                for target in models:
                    for pred in models:
                        score = label if pred == models[1] else float(case % 5 == batch)
                        rows.append(dict(target_model=target, predictor_model=pred, case_id=case,
                                         batch_type=batch, y=label, p_Yes=score))
        pairs = paired_scores(pd.DataFrame(rows), n_boot=40)
        self.assertEqual(pairs["n_boot_valid"], 40)
        for key in ("mean_self_advantage", "ci_low", "ci_high"):
            self.assertAlmostEqual(pairs[key], 0.)

    def test_vectorized_auc_matches_sklearn_for_ties_and_weights(self):
        from sklearn.metrics import roc_auc_score
        from scripts.analyze_cross_pairs import bootstrap_auc

        y = np.array([0, 1, 0, 1, 1])
        scores = np.array([.2, .2, .3, .7, .7])
        weights = np.array([[1, 1, 1, 1, 1], [3, 0, 1, 1, 0], [1, 1, 0, 0, 0]])
        expected = [roc_auc_score(y, scores, sample_weight=w) for w in weights]
        np.testing.assert_allclose(bootstrap_auc(y, scores, weights), expected)

    def test_identical_scores_have_zero_paired_interval(self):
        y = np.array([0, 1, 0, 1])
        scores = {"self": np.array([0.2, 0.8, 0.3, 0.7]), "cross": np.array([0.2, 0.8, 0.3, 0.7])}
        _, samples = paired_bootstrap(y, scores, np.array([0, 0, 1, 1]), 50, np.random.default_rng(0))
        self.assertTrue(np.array_equal(samples["self"], samples["cross"]))

    def test_bootstrap_keeps_batches_of_a_case_together(self):
        y = np.array([0, 1, 0, 1])
        scores = {"self": np.array([0.2, 0.8, 0.3, 0.7])}
        weights = []

        def record_weights(labels, predictions, sample_weight=None):
            if sample_weight is not None:
                weights.append(sample_weight)
            return 1.0

        with patch("scripts.analyze_cross_prediction.roc_auc_score", side_effect=record_weights):
            paired_bootstrap(y, scores, np.array([0, 0, 1, 1]), 20, np.random.default_rng(0))
        for sample in weights:
            self.assertEqual(sample[0], sample[1])
            self.assertEqual(sample[2], sample[3])

    def test_single_class_subsets_have_undefined_auroc(self):
        comparison = load_comparison(self.targets, self.prediction_paths())
        comparison["y"] = 0
        summary, differences = analyze(comparison, n_boot=10)
        self.assertTrue(summary["auroc"].isna().all())
        self.assertTrue(differences["delta_auroc"].isna().all())
        self.assertTrue((summary["n_boot_valid"] == 0).all())

    def test_reject_missing_duplicate_and_mismatched_forecasts(self):
        paths = self.prediction_paths()
        original = [json.loads(line) for line in paths[0].read_text().splitlines()]
        for mutation in ("missing", "duplicate", "prompt", "examples", "probability"):
            rows = copy.deepcopy(original)
            if mutation == "missing":
                rows.pop()
            elif mutation == "duplicate":
                rows.append(rows[0])
            elif mutation == "prompt":
                rows[0]["prompt_version"] = "old"
            elif mutation == "examples":
                rows[0]["example_sha256"] = "wrong"
            else:
                rows[0]["p_Yes"] = float("nan")
            write_jsonl(paths[0], rows)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                load_comparison(self.targets, paths)

    def test_analysis_command_writes_all_four_artifacts(self):
        from scripts.analyze_cross_prediction import main as analyze_main

        output = self.root / "analysis"
        paths = self.prediction_paths()
        args = ["analyze", "--target-results", *map(str, self.targets),
                "--predictions", *map(str, paths), "--output-dir", str(output), "--n-boot", "10"]
        with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
            analyze_main()
        self.assertEqual({path.name for path in output.iterdir()}, {
            "metrics.csv", "self_advantage.csv", "trials.csv", "auroc_matrix.csv",
        })
        self.assertIn("delta_auroc", (output / "self_advantage.csv").read_text())


if __name__ == "__main__":
    unittest.main()
