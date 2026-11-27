# main.py

import tkinter as tk
import numpy as np

from modules.input_processor import InputProcessor
from modules.neural_abductor import NeuralAbductor
from modules.symbolic_engine import SymbolicEngine
from modules.decision_controller import DecisionController
from ui.dashboard import ARCDashboard

# Switch between:
#   "local_showcase" -> 8-scenario visual presentation mode
#   "arc_agi3"       -> real ARC-AGI-3 environment via arc-agi toolkit
MODE = "local_showcase"
ARC_GAME_ID = "ls20"
OLLAMA_MODEL = "huihui_ai/qwen3.5-abliterated:4b"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"


class LocalShowcaseEnv:
    """Lightweight grid container for the local 8-scenario Tkinter showcase."""

    def __init__(self, width=6, height=6):
        self.width = width
        self.height = height
        self.current_task = "color_transform"
        self.grid = np.zeros((height, width), dtype=int)
        self.action_space = []

    def reset(self, task_key=None):
        if task_key:
            self.current_task = task_key
        if self.grid is None or self.grid.size == 0:
            self.grid = np.zeros((self.height, self.width), dtype=int)
        return self.grid

    def step(self, action_name):
        return False, f"Executed {action_name} in {self.current_task}"


def build_environment():
    if MODE == "arc_agi3":
        from modules.arc_agi3_adapter import ARCAGI3Adapter
        return ARCAGI3Adapter(game_id=ARC_GAME_ID)
    return LocalShowcaseEnv(width=6, height=6)


def main():
    env = build_environment()
    input_processor = InputProcessor()
    neural_abductor = NeuralAbductor(model=OLLAMA_MODEL, endpoint=OLLAMA_URL)
    symbolic_engine = SymbolicEngine()
    controller = DecisionController(env, input_processor, neural_abductor, symbolic_engine)

    root = tk.Tk()
    dashboard = ARCDashboard(root, env, controller.execute_step)

    # Ensure Tabula Rasa memory wipes whenever a scenario loads or resets
    orig_load = dashboard.load_current_scenario

    def load_with_memory_wipe():
        task_key = None
        if hasattr(dashboard, "scenarios") and hasattr(dashboard, "current_scenario_idx"):
            item = dashboard.scenarios[dashboard.current_scenario_idx]
            task_key = item[0] if isinstance(item, (tuple, list)) else item
        controller.reset_episode(task_key)
        return orig_load()

    dashboard.load_current_scenario = load_with_memory_wipe
    load_with_memory_wipe()

    root.mainloop()


if __name__ == "__main__":
    main()