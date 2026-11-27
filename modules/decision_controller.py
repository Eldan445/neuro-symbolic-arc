# modules/decision_controller.py

import numpy as np


class DecisionController:
    """
    Domain-agnostic orchestrator connecting:
      InputProcessor -> NeuralAbductor (System 1) -> SymbolicEngine (System 2) -> Environment.
    Forwards salient object centroids to System 2 for complex (x, y) targeting and
    amortizes System 1 LLM calls across deterministic fast-path steps on CPU.
    """

    def __init__(self, env, input_processor, neural_abductor, symbolic_engine, llm_interval=15):
        self.env = env
        self.input_processor = input_processor
        self.neural_abductor = neural_abductor
        self.symbolic_engine = symbolic_engine
        self.llm_interval = llm_interval
        self.step_count = 0
        self.recent_transitions = []

    def reset_episode(self, task_key=None):
        """Enforces Tabula Rasa memory wipe across perception, symbolic, and neural layers."""
        self.step_count = 0
        self.recent_transitions.clear()

        for component in (self.input_processor, self.symbolic_engine, self.neural_abductor):
            if hasattr(component, "reset_memory"):
                component.reset_memory()

        if hasattr(self.env, "reset"):
            try:
                return self.env.reset(task_key)
            except TypeError:
                return self.env.reset()
        return getattr(self.env, "grid", None)

    def _get_available_actions(self):
        if hasattr(self.env, "get_available_actions"):
            return self.env.get_available_actions()
        space = getattr(self.env, "action_space", None) or []
        return [
            {
                "name": getattr(a, "name", str(a)),
                "action_obj": a,
                "is_complex": bool(getattr(a, "is_complex", lambda: False)()),
            }
            for a in space
        ]

    def execute_step(self):
        """Executes one perception -> reasoning/fast-path -> environment step cycle."""
        self.step_count += 1
        grid = getattr(self.env, "grid", None)
        available_actions = self._get_available_actions()

        features = (
            self.input_processor.process(grid, available_actions, self.recent_transitions[-4:])
            if hasattr(self.input_processor, "process")
            else {"shape": np.asarray(grid).shape if grid is not None else (0, 0)}
        )
        salient_objects = features.get("objects")

        # Consult System 1 (Ollama) on step 1 and every llm_interval steps; use System 2 fast-path in between
        use_deliberative_llm = (self.step_count == 1) or (self.step_count % self.llm_interval == 0)

        fast_verdict = None
        if hasattr(self.symbolic_engine, "predict_fast_action"):
            try:
                fast_verdict = self.symbolic_engine.predict_fast_action(
                    grid,
                    available_actions,
                    allow_fast_explore=(not use_deliberative_llm),
                    objects=salient_objects,
                )
            except TypeError:
                fast_verdict = self.symbolic_engine.predict_fast_action(
                    grid,
                    available_actions,
                    allow_fast_explore=(not use_deliberative_llm),
                )

        if fast_verdict is not None:
            verdict = fast_verdict
            hypothesis = "System 2 amortized fast-path active."
        else:
            proposal = self.neural_abductor.propose(features, available_actions)
            try:
                verdict = self.symbolic_engine.verify(
                    proposal, grid, available_actions, objects=salient_objects
                )
            except TypeError:
                verdict = self.symbolic_engine.verify(proposal, grid, available_actions)
            hypothesis = (proposal or {}).get("hypothesis", "Exploring state transition.")

        action_name = verdict.get("action")
        x = verdict.get("x")
        y = verdict.get("y")
        reason = verdict.get("reason", "Verified.")
        thought_text = f"Abduction: {hypothesis} | Symbolic Check: {reason}"

        if not action_name:
            return False, "No valid action available", thought_text

        prev_grid = np.asarray(grid).copy() if grid is not None else None

        if hasattr(self.env, "step") and self.env.__class__.__name__ == "ARCAGI3Adapter":
            done, status_msg, changed_cells = self.env.step(
                action_name=action_name,
                x=x,
                y=y,
                reasoning_text=thought_text,
            )
        else:
            step_res = (
                self.env.step(action_name)
                if hasattr(self.env, "step")
                else (False, f"Step {self.step_count} complete")
            )
            if isinstance(step_res, tuple) and len(step_res) >= 2:
                done, status_msg = bool(step_res[0]), str(step_res[1])
            else:
                done, status_msg = False, f"Executed {action_name} (step {self.step_count})"

            curr_local = getattr(self.env, "grid", None)
            if (
                prev_grid is not None
                and curr_local is not None
                and prev_grid.shape == np.asarray(curr_local).shape
            ):
                changed_cells = int(np.sum(prev_grid != np.asarray(curr_local)))
            else:
                changed_cells = 1

        curr_grid = getattr(self.env, "grid", None)
        try:
            self.symbolic_engine.record_outcome(
                prev_grid, action_name, x, y, changed_cells, next_grid=curr_grid
            )
        except TypeError:
            self.symbolic_engine.record_outcome(prev_grid, action_name, x, y, changed_cells)

        self.recent_transitions.append(
            {
                "step": self.step_count,
                "action": action_name,
                "x": x,
                "y": y,
                "changed_cells": changed_cells,
            }
        )

        return done, status_msg, thought_text