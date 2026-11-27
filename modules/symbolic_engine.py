# modules/symbolic_engine.py

import hashlib
import numpy as np


class SymbolicEngine:
    """
    Domain-agnostic System 2 verifier.
    Uses HUD-filtered state hashing, capped momentum, and object-centroid
    targeting for complex (x, y) actions without game-specific rules.
    """

    def __init__(self, max_momentum_streak=2):
        self.max_momentum_streak = max_momentum_streak
        self.blocked_by_state = {}
        self.state_action_counts = {}
        self.visited_states = set()
        self.global_action_counts = {}
        self.max_delta_seen = 0
        self.last_action = None
        self.last_delta = 0
        self.last_was_revisit = False
        self.sticky_banned_action = None
        self.streak = 0

    def reset_memory(self):
        """Tabula Rasa reset: clears all episodic state hashes, blocks, and streaks."""
        self.blocked_by_state.clear()
        self.state_action_counts.clear()
        self.visited_states.clear()
        self.global_action_counts.clear()
        self.max_delta_seen = 0
        self.last_action = None
        self.last_delta = 0
        self.last_was_revisit = False
        self.sticky_banned_action = None
        self.streak = 0

    @staticmethod
    def hash_grid(grid):
        if grid is None:
            return "none"
        arr = np.asarray(grid, dtype=int)
        if arr.ndim == 2 and arr.shape[0] >= 16:
            arr = arr[:-2, :]
        return hashlib.md5(arr.tobytes()).hexdigest()

    @staticmethod
    def _action_signature(action_name, x=None, y=None):
        if x is not None and y is not None:
            return f"{action_name}@({int(x)},{int(y)})"
        return str(action_name)

    def _stagnant_threshold(self):
        return max(3, self.max_delta_seen // 6) if self.max_delta_seen >= 12 else 0

    def record_outcome(self, prev_grid, action_name, x=None, y=None, changed_cells=None, next_grid=None):
        prev_hash = self.hash_grid(prev_grid)
        self.visited_states.add(prev_hash)

        sig = self._action_signature(action_name, x, y)
        if prev_grid is not None and next_grid is not None:
            p_arr = np.asarray(prev_grid, dtype=int)
            n_arr = np.asarray(next_grid, dtype=int)
            if p_arr.shape == n_arr.shape and p_arr.ndim == 2 and p_arr.shape[0] >= 16:
                delta = int(np.sum(p_arr[:-2, :] != n_arr[:-2, :]))
            elif p_arr.shape == n_arr.shape:
                delta = int(np.sum(p_arr != n_arr))
            else:
                delta = int(changed_cells or 0)
        else:
            delta = int(changed_cells) if isinstance(changed_cells, int) else 0

        if delta > self.max_delta_seen:
            self.max_delta_seen = delta

        self.global_action_counts[action_name] = self.global_action_counts.get(action_name, 0) + 1
        self.state_action_counts.setdefault(prev_hash, {})
        self.state_action_counts[prev_hash][sig] = self.state_action_counts[prev_hash].get(sig, 0) + 1

        if action_name == self.last_action and delta > self._stagnant_threshold():
            self.streak += 1
        else:
            self.streak = 1 if delta > self._stagnant_threshold() else 0

        self.last_action = action_name
        self.last_delta = delta

        if next_grid is not None:
            next_hash = self.hash_grid(next_grid)
            self.last_was_revisit = next_hash in self.visited_states
            self.visited_states.add(next_hash)
        else:
            self.last_was_revisit = (delta == 0)

        if delta <= self._stagnant_threshold():
            self.blocked_by_state.setdefault(prev_hash, set()).add(sig)
            self.sticky_banned_action = action_name
            self.streak = 0
        else:
            self.sticky_banned_action = None

    @staticmethod
    def _candidate_coords(w, h, objects=None):
        """Extracts (x, y) click targets from salient object centers, plus grid center."""
        coords = []
        seen = set()
        for obj in (objects or {}).values():
            center = obj.get("center")
            if center and len(center) == 2:
                # center is (row, col) -> x=col, y=row
                cx = int(np.clip(center[1], 0, w - 1))
                cy = int(np.clip(center[0], 0, h - 1))
                if (cx, cy) not in seen:
                    seen.add((cx, cy))
                    coords.append((cx, cy))
        if (w // 2, h // 2) not in seen:
            coords.append((w // 2, h // 2))
        return coords

    def _rank_unblocked_actions(self, legal_map, state_key, blocked_here, excluded_actions, w, h, objects=None):
        excluded = set(excluded_actions or [])
        state_counts = self.state_action_counts.get(state_key, {})
        ranked = []
        coord_targets = self._candidate_coords(w, h, objects)

        for cand_name, cand_meta in legal_map.items():
            if cand_name in excluded:
                continue
            if cand_meta.get("is_complex"):
                for cx, cy in coord_targets:
                    cand_sig = self._action_signature(cand_name, cx, cy)
                    if cand_sig in blocked_here:
                        continue
                    local_uses = state_counts.get(cand_sig, 0)
                    global_uses = self.global_action_counts.get(cand_name, 0)
                    ranked.append((local_uses, global_uses, cand_name, cx, cy))
            else:
                cand_sig = self._action_signature(cand_name, None, None)
                if cand_sig in blocked_here:
                    continue
                local_uses = state_counts.get(cand_sig, 0)
                global_uses = self.global_action_counts.get(cand_name, 0)
                ranked.append((local_uses, global_uses, cand_name, None, None))

        ranked.sort(key=lambda item: (item[0], item[1]))
        return [(name, cx, cy) for _, _, name, cx, cy in ranked]

    def predict_fast_action(self, grid, available_actions, allow_fast_explore=True, objects=None):
        legal_map = {
            item["name"]: item for item in (available_actions or []) if "name" in item
        }
        if not legal_map:
            return None

        h, w = (np.asarray(grid).shape if grid is not None else (64, 64))
        state_key = self.hash_grid(grid)
        self.visited_states.add(state_key)
        blocked_here = self.blocked_by_state.get(state_key, set())
        state_counts = self.state_action_counts.get(state_key, {})

        # 1. Short momentum on simple directional moves into novel states
        productive_threshold = max(8, self.max_delta_seen // 2) if self.max_delta_seen >= 8 else 8
        if (
            self.last_action in legal_map
            and not legal_map[self.last_action].get("is_complex")
            and self.last_delta >= productive_threshold
            and not self.last_was_revisit
            and 1 <= self.streak < self.max_momentum_streak
        ):
            mom_sig = self._action_signature(self.last_action, None, None)
            if mom_sig not in blocked_here and state_counts.get(mom_sig, 0) == 0:
                return {
                    "verified": True,
                    "fast_path": True,
                    "reason": f"Novel-state momentum ({self.streak + 1}/{self.max_momentum_streak}) along '{self.last_action}'.",
                    "confidence": 0.91,
                    "action": self.last_action,
                    "x": None,
                    "y": None,
                }

        # 2. Immediate pivot after blocked move or fruitless click
        if self.sticky_banned_action:
            excluded = {self.sticky_banned_action} if len(legal_map) > 1 else set()
            ranked = self._rank_unblocked_actions(
                legal_map, state_key, blocked_here, excluded, w, h, objects=objects
            )
            if ranked:
                alt_name, alt_x, alt_y = ranked[0]
                return {
                    "verified": True,
                    "fast_path": True,
                    "reason": f"Wall/click pivot: '{self.sticky_banned_action}' had no effect; trying '{self._action_signature(alt_name, alt_x, alt_y)}'.",
                    "confidence": 0.89,
                    "action": alt_name,
                    "x": alt_x,
                    "y": alt_y,
                }

        # 3. Novelty-first frontier search across states and object centroids
        if allow_fast_explore:
            ranked = self._rank_unblocked_actions(
                legal_map, state_key, blocked_here, set(), w, h, objects=objects
            )
            if ranked:
                best_name, best_x, best_y = ranked[0]
                return {
                    "verified": True,
                    "fast_path": True,
                    "reason": f"Frontier search: selecting '{self._action_signature(best_name, best_x, best_y)}'.",
                    "confidence": 0.85,
                    "action": best_name,
                    "x": best_x,
                    "y": best_y,
                }

        return None

    def verify(self, proposal, grid, available_actions, objects=None):
        action_name = (proposal or {}).get("action")
        x = (proposal or {}).get("x")
        y = (proposal or {}).get("y")

        legal_map = {
            item["name"]: item for item in (available_actions or []) if "name" in item
        }
        if not legal_map:
            return {
                "verified": False,
                "reason": "No legal actions available.",
                "confidence": 0.0,
                "action": None,
                "x": None,
                "y": None,
            }

        if action_name not in legal_map:
            action_name = next(iter(legal_map.keys()))

        h, w = (np.asarray(grid).shape if grid is not None else (64, 64))
        state_key = self.hash_grid(grid)
        self.visited_states.add(state_key)
        blocked_here = self.blocked_by_state.get(state_key, set())
        state_counts = self.state_action_counts.get(state_key, {})

        action_meta = legal_map[action_name]
        is_complex = bool(action_meta.get("is_complex", False))
        clean_x, clean_y = None, None
        if is_complex:
            if x is None or y is None:
                targets = self._candidate_coords(w, h, objects)
                clean_x, clean_y = targets[0]
            else:
                if not (0 <= int(x) < w and 0 <= int(y) < h):
                    return {
                        "verified": False,
                        "reason": f"Coordinates ({x}, {y}) out of bounds ({w}x{h}).",
                        "confidence": 0.1,
                        "action": action_name,
                        "x": None,
                        "y": None,
                    }
                clean_x, clean_y = int(x), int(y)

        sig = self._action_signature(action_name, clean_x, clean_y)
        excluded = {self.sticky_banned_action} if (self.sticky_banned_action and len(legal_map) > 1) else set()

        if sig in blocked_here or action_name in excluded or state_counts.get(sig, 0) >= 1:
            ranked = self._rank_unblocked_actions(
                legal_map, state_key, blocked_here, excluded, w, h, objects=objects
            )
            if ranked:
                alt_name, alt_x, alt_y = ranked[0]
                return {
                    "verified": True,
                    "reason": f"Symbolic override: pivoting to unblocked '{self._action_signature(alt_name, alt_x, alt_y)}'.",
                    "confidence": 0.88,
                    "action": alt_name,
                    "x": alt_x,
                    "y": alt_y,
                }

        return {
            "verified": True,
            "reason": f"Deliberative proposal '{sig}' verified unblocked and novel.",
            "confidence": 0.90,
            "action": action_name,
            "x": clean_x,
            "y": clean_y,
        }