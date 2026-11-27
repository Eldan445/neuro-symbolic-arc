# evaluate_arc_suite.py

import json
import time
import arc_agi
from modules.arc_agi3_adapter import ARCAGI3Adapter
from modules.input_processor import InputProcessor
from modules.neural_abductor import NeuralAbductor
from modules.symbolic_engine import SymbolicEngine
from modules.decision_controller import DecisionController

MAX_GAMES = 10
STEPS_PER_GAME = 40
BONUS_STEPS_ON_CLEAR = 60
LLM_INTERVAL = 20
OLLAMA_MODEL = "huihui_ai/qwen3.5-abliterated:4b"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


def discover_game_ids(arcade):
    """Extracts available game IDs from Arcade without hard-coding names."""
    raw = getattr(arcade, "environments", None)
    if raw is None and hasattr(arcade, "get_environments"):
        raw = arcade.get_environments()
    game_ids = []
    for item in (raw or []):
        gid = getattr(item, "game_id", None) or getattr(item, "id", None) or str(item)
        if gid:
            # Strip version suffix if formatted as 'gameid-hash'
            clean_id = gid.split("-")[0] if "-" in gid else gid
            if clean_id not in game_ids:
                game_ids.append(clean_id)
    return game_ids


def main():
    print(f"=== Warming up '{OLLAMA_MODEL}' in RAM ===")
    neural_abductor = NeuralAbductor(model=OLLAMA_MODEL, endpoint=OLLAMA_URL, timeout=120)
    t0 = time.time()
    print(f"Warmup complete in {time.time() - t0:.2f}s (ready={neural_abductor.warmup()})")

    arcade = arc_agi.Arcade()
    game_ids = discover_game_ids(arcade)
    print(f"\nDiscovered {len(game_ids)} ARC-AGI-3 environments: {game_ids}")

    # Prioritize other environments before ls20
    ordered_games = [g for g in game_ids if g != "ls20"] + (["ls20"] if "ls20" in game_ids else [])
    target_games = ordered_games[:MAX_GAMES]

    input_processor = InputProcessor()
    symbolic_engine = SymbolicEngine(max_momentum_streak=2)
    results_summary = []

    for idx, gid in enumerate(target_games, start=1):
        print(f"\n==========================================")
        print(f"[{idx}/{len(target_games)}] Evaluating Environment: '{gid}' (Tabula Rasa)")
        print(f"==========================================")

        try:
            env = ARCAGI3Adapter(game_id=gid, arcade=arcade)
        except Exception as exc:
            print(f"Skipping '{gid}' (init error: {exc})")
            continue

        controller = DecisionController(
            env, input_processor, neural_abductor, symbolic_engine, llm_interval=LLM_INTERVAL
        )
        controller.reset_episode(gid)

        actions_desc = [
            f"{a['name']}{'(xy)' if a['is_complex'] else ''}" for a in env.get_available_actions()
        ]
        print(f"Legal actions: {actions_desc}")

        prev_levels = 0
        max_budget = STEPS_PER_GAME
        step_idx = 0

        while step_idx < max_budget:
            step_idx += 1
            done, status_msg, thought = controller.execute_step()
            curr_levels = getattr(env.last_obs, "levels_completed", 0) if env.last_obs else 0

            if curr_levels > prev_levels:
                print(f"  >>> LEVEL CLEARED on '{gid}'! Reached Level {curr_levels} at Step {step_idx}!")
                input_processor.reset_memory()
                symbolic_engine.reset_memory()
                neural_abductor.reset_memory()
                controller.recent_transitions.clear()
                controller.step_count = 0
                prev_levels = curr_levels
                max_budget += BONUS_STEPS_ON_CLEAR

            if step_idx % 10 == 0 or done or "GAME_OVER" in status_msg:
                print(f"  [Step {step_idx}/{max_budget}] {status_msg}")

            if done:
                print(f"  >>> FULL VICTORY on '{gid}' in {step_idx} steps!")
                break

        results_summary.append((gid, prev_levels, step_idx))

    print("\n=== Multi-Environment Summary ===")
    for gid, lvls, stp in results_summary:
        print(f"  - {gid}: {lvls} level(s) cleared in {stp} steps")

    print("\n=== Closing Unified ARC-AGI-3 Scorecard ===")
    final_card = arcade.close_scorecard()
    if final_card:
        try:
            print(json.dumps(final_card.model_dump(), indent=2))
        except AttributeError:
            print(final_card)
    else:
        print(arcade.get_scorecard())


if __name__ == "__main__":
    main()