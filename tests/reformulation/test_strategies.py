import unittest

from reformulation.config import ContextConfig
from reformulation.strategies import select_context
from reformulation.types import EvaluationSummary, HistoryItem, InstanceEvalResult


def make_history_item(
    iteration: int,
    model_id: str,
    total_time_s: float | None,
    validity_label: str,
    profile_times: dict[str, float] | None = None,
) -> HistoryItem:
    evaluation = None
    runtime_summary = {
        "total_time_s": total_time_s,
        "mean_instance_time_s": total_time_s,
        "timeout_instances": 0,
    }
    if total_time_s is not None and validity_label == "valid":
        profile = profile_times or {"inst_1": total_time_s}
        evaluation = EvaluationSummary(
            valid=True,
            completed=True,
            capped_by_timeout=False,
            validity_label="valid",
            total_time_s=total_time_s,
            mean_instance_time_s=total_time_s / len(profile),
            std_total_time_s=0.0,
            solved_instances=len(profile),
            total_instances=len(profile),
            timeout_instances=0,
            unsat_instances=0,
            error_instances=0,
            semantic_invalid_instances=0,
            iteration_timeout_s=100.0,
            per_instance=[
                InstanceEvalResult(
                    instance_id=instance_id,
                    mean_time_s=mean_time_s,
                    std_time_s=0.0,
                    repeat_times_s=[mean_time_s],
                    solved_repeats=1,
                    timeout_repeats=0,
                    validity_label="valid",
                    error_label=None,
                )
                for instance_id, mean_time_s in profile.items()
            ],
            stop_reason=None,
        )
    return HistoryItem(
        card_id=f"card_{iteration}",
        iteration=iteration,
        model_id=model_id,
        validity_label=validity_label,
        runtime_summary=runtime_summary,
        answer_text=(
            f"## Rationale\nanswer {iteration} uses modelling idea {iteration}\n\n"
            f"## Final Model\n```python\nx = {iteration}\n```"
        ),
        reasoning_text=f"reasoning {iteration}",
        candidate_code_path=None,
        error_label=None if validity_label == "valid" else validity_label,
        evaluation_summary=evaluation,
        parse_status="ok" if validity_label == "valid" else validity_label,
        parse_error=None,
    )


class RetentionStrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.history = [
            make_history_item(1, "m1", 9.0, "valid"),
            make_history_item(2, "m2", None, "invalid_error"),
            make_history_item(3, "m3", 3.0, "valid"),
            make_history_item(4, "m4", 5.0, "valid"),
        ]

    def test_sampling_keeps_nothing(self) -> None:
        ctx = select_context(self.history, ContextConfig(retention_strategy="sampling"))
        self.assertEqual(ctx.card_ids, [])
        self.assertEqual(ctx.rendered_text, "")

    def test_walk_keeps_last_x_attempts_even_if_invalid(self) -> None:
        history = self.history[:3]
        history[-1] = make_history_item(3, "m3", None, "syntax_error")
        ctx = select_context(history, ContextConfig(retention_strategy="walk", retention_x=2))
        self.assertEqual(ctx.card_ids, ["card_2", "card_3"])

    def test_elitist_keeps_best_valid_attempts_in_history_order(self) -> None:
        ctx = select_context(self.history, ContextConfig(retention_strategy="elitist", retention_x=2))
        self.assertEqual(ctx.card_ids, ["card_3", "card_4"])

    def test_pdr_selects_fastest_then_profile_diverse_valid_attempts(self) -> None:
        history = [
            make_history_item(1, "m1", 10.0, "valid", {"inst_a": 1.0, "inst_b": 9.0}),
            make_history_item(2, "m2", None, "invalid_unsat"),
            make_history_item(3, "m3", 12.0, "valid", {"inst_a": 9.0, "inst_b": 1.0}),
            make_history_item(4, "m4", 11.0, "valid", {"inst_a": 1.1, "inst_b": 9.9}),
        ]
        ctx = select_context(history, ContextConfig(retention_strategy="pdr", retention_x=2))

        self.assertEqual(ctx.card_ids, ["card_1", "card_3"])
        self.assertNotIn("card_2", ctx.card_ids)
        self.assertIn("x = 1", ctx.rendered_text)
        self.assertIn("x = 3", ctx.rendered_text)
        self.assertNotIn("x = 4", ctx.rendered_text)

    def test_pdr_is_deterministic_and_excludes_duplicate_models(self) -> None:
        history = [
            make_history_item(1, "mA", 10.0, "valid", {"inst_a": 1.0, "inst_b": 9.0}),
            make_history_item(2, "mA", 8.0, "valid", {"inst_a": 1.0, "inst_b": 9.0}),
            make_history_item(3, "mB", 12.0, "valid", {"inst_a": 9.0, "inst_b": 1.0}),
        ]
        first = select_context(history, ContextConfig(retention_strategy="pdr", retention_x=2))
        second = select_context(history, ContextConfig(retention_strategy="pdr", retention_x=2))

        self.assertEqual(first.card_ids, second.card_ids)
        self.assertEqual(first.card_ids, ["card_1", "card_3"])
        self.assertNotIn("card_2", first.card_ids)

    def test_pdr_returns_empty_context_without_valid_candidates(self) -> None:
        history = [
            make_history_item(1, "m1", None, "invalid_unsat"),
            make_history_item(2, "m2", None, "invalid_error"),
        ]
        ctx = select_context(history, ContextConfig(retention_strategy="pdr", retention_x=2))

        self.assertEqual(ctx.card_ids, [])
        self.assertEqual(ctx.rendered_text, "")

    def test_pdr_warmstart_samples_until_initial_window_then_matches_pdr(self) -> None:
        history = [
            make_history_item(1, "m1", 10.0, "valid", {"inst_a": 1.0, "inst_b": 9.0}),
            make_history_item(2, "m2", None, "invalid_unsat"),
            make_history_item(3, "m3", 12.0, "valid", {"inst_a": 9.0, "inst_b": 1.0}),
            make_history_item(4, "m4", 11.0, "valid", {"inst_a": 1.1, "inst_b": 9.9}),
        ]
        config = ContextConfig(retention_strategy="pdr_warmstart", retention_x=2)

        before_init = select_context(history[:3], config)
        after_init = select_context(history, config)
        plain_pdr = select_context(history, ContextConfig(retention_strategy="pdr", retention_x=2))

        self.assertEqual(before_init.card_ids, [])
        self.assertEqual(before_init.rendered_text, "")
        self.assertEqual(after_init.card_ids, plain_pdr.card_ids)
        self.assertEqual(after_init.card_ids, ["card_1", "card_3"])
        self.assertEqual(after_init.retention_strategy, "pdr_warmstart")
        self.assertIn("## Measured Performance", after_init.rendered_text)
        self.assertNotIn("card_2", after_init.card_ids)

    def test_walk_plus_elitist_deduplicates_and_renders_chronologically(self) -> None:
        ctx = select_context(
            self.history,
            ContextConfig(retention_strategy="walk+elitist", retention_x=2, retention_y=1),
        )
        self.assertEqual(ctx.card_ids, ["card_3", "card_4"])
        self.assertIn("x = 3", ctx.rendered_text)
        self.assertIn("x = 4", ctx.rendered_text)

    def test_full_history_keeps_all_history_in_order(self) -> None:
        ctx = select_context(self.history, ContextConfig(retention_strategy="full_history"))
        self.assertEqual(ctx.card_ids, ["card_1", "card_2", "card_3", "card_4"])
        self.assertEqual([item.iteration for item in ctx.selected_items], [1, 2, 3, 4])


class EohStrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = ContextConfig(retention_strategy="eoh", retention_x=3)

    def test_init_phase_runs_plain_generation_even_with_invalid_attempts(self) -> None:
        history = [
            make_history_item(1, "m1", None, "invalid_unsat"),
            make_history_item(2, "m2", None, "invalid_error"),
            make_history_item(3, "m3", None, "missing_code_block"),
        ]
        ctx = select_context(history, self.config, iteration=4)
        self.assertEqual(ctx.selected_items, [])
        self.assertIsNone(ctx.task_operator)
        self.assertEqual(ctx.rendered_text, "")

    def test_no_operator_fires_before_initial_window_even_with_valid_candidates(self) -> None:
        history = [
            make_history_item(1, "m1", 9.0, "valid"),
            make_history_item(2, "m2", 5.0, "valid"),
        ]
        ctx = select_context(history, self.config, iteration=3)
        self.assertIsNone(ctx.task_operator)
        self.assertEqual(ctx.selected_items, [])

    def test_operator_cycle_starts_after_initial_two_pop_windows(self) -> None:
        history = [
            make_history_item(1, "m1", 9.0, "valid"),
            make_history_item(2, "m2", 5.0, "valid"),
            make_history_item(3, "m3", 3.0, "valid"),
            make_history_item(4, "m4", 7.0, "valid"),
            make_history_item(5, "m5", None, "invalid_error"),
            make_history_item(6, "m6", 4.0, "valid"),
        ]
        e1_ctx = select_context(history, self.config, iteration=7)
        e2_ctx = select_context([*history, make_history_item(7, "m7", 8.0, "valid")], self.config, iteration=8)
        m1_ctx = select_context([*history, make_history_item(7, "m7", 8.0, "valid"), make_history_item(8, "m8", 6.0, "valid")], self.config, iteration=9)
        m2_ctx = select_context(
            [
                *history,
                make_history_item(7, "m7", 8.0, "valid"),
                make_history_item(8, "m8", 6.0, "valid"),
                make_history_item(9, "m9", 2.0, "valid"),
            ],
            self.config,
            iteration=10,
        )
        self.assertEqual(e1_ctx.task_operator, "e1")
        self.assertEqual(e2_ctx.task_operator, "e2")
        self.assertEqual(m1_ctx.task_operator, "m1")
        self.assertEqual(m2_ctx.task_operator, "m2")
        self.assertEqual(len(e1_ctx.selected_items), 2)
        self.assertEqual(len(e2_ctx.selected_items), 2)
        self.assertEqual(len(m1_ctx.selected_items), 1)
        self.assertEqual(len(m2_ctx.selected_items), 1)
        for ctx in (e1_ctx, e2_ctx, m1_ctx, m2_ctx):
            for item in ctx.selected_items:
                self.assertIn(item.model_id, {"m2", "m3", "m4", "m6"})

    def test_rejected_examples_fill_only_when_not_enough_valid_parents(self) -> None:
        history = [
            make_history_item(1, "m1", None, "invalid_unsat"),
            make_history_item(2, "m2", None, "invalid_error"),
            make_history_item(3, "m3", 3.0, "valid"),
            make_history_item(4, "m4", None, "missing_code_block"),
            make_history_item(5, "m5", None, "invalid_error"),
            make_history_item(6, "m6", None, "invalid_unsat"),
        ]
        ctx = select_context(history, self.config, iteration=7)
        self.assertEqual(ctx.task_operator, "e1")
        self.assertEqual(len(ctx.selected_items), 2)
        self.assertEqual([item.model_id for item in ctx.selected_items if item.is_valid_candidate], ["m3"])
        self.assertEqual(len([item for item in ctx.selected_items if not item.is_valid_candidate]), 1)
        self.assertIn("## Parent Models", ctx.rendered_text)
        self.assertIn("## Rejected Examples", ctx.rendered_text)

    def test_rejected_fillers_are_not_selected_when_enough_valid_parents_exist(self) -> None:
        history = [
            make_history_item(1, "m1", 9.0, "valid"),
            make_history_item(2, "m2", None, "invalid_error"),
            make_history_item(3, "m3", 3.0, "valid"),
            make_history_item(4, "m4", None, "missing_code_block"),
            make_history_item(5, "m5", None, "invalid_error"),
            make_history_item(6, "m6", None, "invalid_unsat"),
        ]
        ctx = select_context(history, self.config, iteration=7)
        self.assertEqual(ctx.task_operator, "e1")
        self.assertEqual(len(ctx.selected_items), 2)
        self.assertTrue(all(item.is_valid_candidate for item in ctx.selected_items))
        self.assertEqual({item.model_id for item in ctx.selected_items}, {"m1", "m3"})

    def test_parent_sampling_is_deterministic_per_iteration(self) -> None:
        history = [
            make_history_item(1, "m1", 9.0, "valid"),
            make_history_item(2, "m2", 5.0, "valid"),
            make_history_item(3, "m3", 3.0, "valid"),
            make_history_item(4, "m4", 7.0, "valid"),
            make_history_item(5, "m5", 6.0, "valid"),
            make_history_item(6, "m6", 4.0, "valid"),
        ]
        first = select_context(history, self.config, iteration=7)
        second = select_context(history, self.config, iteration=7)
        self.assertEqual(first.card_ids, second.card_ids)
        self.assertEqual(first.task_operator, second.task_operator)

    def test_eoh_feedback_uses_same_selection_as_eoh_but_renders_feedback(self) -> None:
        history = [
            make_history_item(1, "m1", 9.0, "valid"),
            make_history_item(2, "m2", 5.0, "valid"),
            make_history_item(3, "m3", 3.0, "valid"),
            make_history_item(4, "m4", 7.0, "valid"),
        ]
        eoh_ctx = select_context(history, ContextConfig(retention_strategy="eoh", retention_x=2), iteration=5)
        feedback_ctx = select_context(
            history,
            ContextConfig(retention_strategy="eoh_feedback", retention_x=2),
            iteration=5,
        )

        self.assertEqual(feedback_ctx.task_operator, eoh_ctx.task_operator)
        self.assertEqual(feedback_ctx.card_ids, eoh_ctx.card_ids)
        self.assertEqual(feedback_ctx.retention_strategy, "eoh_feedback")
        self.assertNotIn("## Measured Performance", eoh_ctx.rendered_text)
        self.assertIn("## Measured Performance", feedback_ctx.rendered_text)

    def test_population_excludes_byte_identical_resubmissions(self) -> None:
        config = ContextConfig(retention_strategy="eoh", retention_x=2)
        history = [
            make_history_item(1, "mA", 9.0, "valid"),
            make_history_item(2, "mA", 8.0, "valid"),  # duplicate model_id
            make_history_item(3, "mB", 5.0, "valid"),
            make_history_item(4, "mC", 7.0, "valid"),
        ]
        # Four attempts initialize the size-2 EoH population.
        ctx = select_context(history, config, iteration=5)
        self.assertIsNotNone(ctx.task_operator)
        # Only the first occurrence of mA is eligible; card_2 never appears.
        self.assertNotIn("card_2", ctx.card_ids)
        for item in ctx.selected_items:
            self.assertIn(item.card_id, {"card_1", "card_3", "card_4"})


if __name__ == "__main__":
    unittest.main()
