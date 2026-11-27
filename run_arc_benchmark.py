# run_arc_benchmark.py

import json
import time
from modules.arc_agi3_adapter import ARCAGI3Adapter
from modules.input_processor import InputProcessor
from modules.neural_abductor import NeuralAbductor
from modules.symbolic_engine import SymbolicEngine
from modules.decision_controller import DecisionController

GAME_ID = "ls20"
MAX_STEPS = 250
LLM_INTERVAL = 20
OLLAMA_MODEL = "huihui_ai/qwen3.5-abliterated:4b"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


def main():
    print(f"=== Warming up '{OLLAMA_MODEL}' in RAM ===")
    neural_abductor = NeuralAbductor(model=OLLAMA_MODEL, endpoint=OLLAMA_URL, timeout=120)
    t_warm = time.time()
    warmed = neural_abductor.warmup()
    print(f"Warmup complete in {time.time() - t_warm:.2f}s (ready={warmed})")

    print(f"\n=== Starting Full 7-Level ARC-AGI-3 Run on '{GAME_ID}' (max {MAX_STEPS} steps) ===")
    env = ARCAGI3Adapter(game_id=GAME_ID)
    input_processor = InputProcessor()
    symbolic_engine = SymbolicEngine(max_momentum_streak=3)
    controller = DecisionController(
        env, input_processor, neural_abductor, symbolic_engine, llm_interval=LLM_INTERVAL
    )

    controller.reset_episode(GAME_ID)
    prev_levels = 0
    t_start = time.time()

    for step_idx in range(1, MAX_STEPS + 1):
        t0 = time.time()
        done, status_msg, thought = controller.execute_step()
        elapsed = time.time() - t0

        curr_levels = getattr(env.last_obs, "levels_completed", 0) if env.last_obs else 0
        is_llm_step = "amortized fast-path" not in thought

        # Print every LLM step, every 10th step, or any level/game-over event
        if is_llm_step or step_idx % 10 == 0 or curr_levels > prev_levels or "GAME_OVER" in status_msg or done:
            print(f"[Step {step_idx}/{MAX_STEPS} | {elapsed:.2f}s] {status_msg}")
            if is_llm_step:
                print(f"  LLM Trace: {thought}")

        if curr_levels > prev_levels:
            print(f"\n>>> LEVEL CLEARED! Reached Level {curr_levels}/7 at Step {step_idx} — wiping level memory...\n")
            input_processor.reset_memory()
            symbolic_engine.reset_memory()
            neural_abductor.reset_memory()
            controller.recent_transitions.clear()
            controller.step_count = 0  # Triggers fresh System 1 scan on the new level
            prev_levels = curr_levels

        if "GAME_OVER" in status_msg:
            print(f"\n>>> GAME OVER (all 3 lives spent) at Step {step_idx} — wiping memory for fresh attempt...\n")
            input_processor.reset_memory()
            symbolic_engine.reset_memory()
            neural_abductor.reset_memory()
            controller.recent_transitions.clear()
            controller.step_count = 0

        if done:
            print(f"\n=== FULL VICTORY! Agent cleared all levels of '{GAME_ID}' in {step_idx} steps! ===")
            break

    total_time = time.time() - t_start
    print(f"\n=== Run Finished in {total_time:.1f}s | Closing ARC-AGI-3 Scorecard ===")
    final_scorecard = env.arcade.close_scorecard()
    if final_scorecard:
        try:
            print(json.dumps(final_scorecard.model_dump(), indent=2))
        except AttributeError:
            print(final_scorecard)
    else:
        print(env.arcade.get_scorecard())


if __name__ == "__main__":
    main()