# modules/input_processor.py

import numpy as np


class InputProcessor:
    """
    Domain-general perception layer.
    Extracts playfield dimensions, HUD-filtered motion centroids (row, col),
    salient target objects, and empirically learned action -> (d_row, d_col) vectors.
    """

    def __init__(self):
        self.last_grid = None
        self.max_delta_seen = 0
        self.tried_actions = set()
        self.agent_centroid = None
        self.action_vectors = {}  # action_name -> list of (d_row, d_col) samples

    def reset_memory(self):
        """Tabula Rasa reset: clears frame baseline, centroids, and learned motor vectors."""
        self.last_grid = None
        self.max_delta_seen = 0
        self.tried_actions.clear()
        self.agent_centroid = None
        self.action_vectors.clear()

    @staticmethod
    def _playfield(arr):
        """Excludes bottom 2 HUD/timer rows on large grids while preserving small grids."""
        if arr.ndim == 2 and arr.shape[0] >= 16:
            return arr[:-2, :]
        return arr

    @staticmethod
    def _find_salient_objects(playfield):
        """Finds (row, col) centroids of compact non-background token clusters."""
        unique_vals, counts = np.unique(playfield, return_counts=True)
        if len(unique_vals) <= 1:
            return {}
        bg_token = int(unique_vals[int(np.argmax(counts))])
        objects = {}
        for tok, cnt in zip(unique_vals, counts):
            tok_int, cnt_int = int(tok), int(cnt)
            if tok_int == bg_token or cnt_int > 120:
                continue
            ys, xs = np.where(playfield == tok_int)
            if len(ys) > 0:
                objects[tok_int] = {
                    "count": cnt_int,
                    "center": (int(round(float(ys.mean()))), int(round(float(xs.mean())))),
                }
        return dict(list(objects.items())[:6])

    def get_learned_controls(self):
        """Returns mean (d_row, d_col) displacement per action learned from interaction."""
        learned = {}
        for act, samples in self.action_vectors.items():
            if samples:
                avg_r = int(round(sum(s[0] for s in samples) / len(samples)))
                avg_c = int(round(sum(s[1] for s in samples) / len(samples)))
                learned[act] = (avg_r, avg_c)
        return learned

    def process(self, grid, available_actions=None, recent_transitions=None):
        legal_names = [a.get("name") for a in (available_actions or []) if a.get("name")]

        for t in (recent_transitions or []):
            act = t.get("action")
            if act:
                self.tried_actions.add(act)
            chg = t.get("changed_cells", 0)
            if isinstance(chg, int) and chg > self.max_delta_seen:
                self.max_delta_seen = chg

        untried = [name for name in legal_names if name not in self.tried_actions]

        if grid is None:
            return {
                "shape": (0, 0),
                "changed_from_prev": 0,
                "max_delta_seen": self.max_delta_seen,
                "agent_pos": None,
                "objects": {},
                "learned_controls": self.get_learned_controls(),
                "available_actions": legal_names,
                "untried_actions": untried,
                "recent_transitions": recent_transitions or [],
            }

        arr = np.asarray(grid, dtype=int)
        h, w = arr.shape if arr.ndim == 2 else (1, arr.size)
        pf = self._playfield(arr)

        changed_cells = 0
        if self.last_grid is not None and self.last_grid.shape == arr.shape:
            prev_pf = self._playfield(self.last_grid)
            diff_mask = (prev_pf != pf)
            changed_cells = int(np.sum(diff_mask))
            if changed_cells > self.max_delta_seen:
                self.max_delta_seen = changed_cells

            if changed_cells >= max(6, self.max_delta_seen // 3):
                ys, xs = np.where(diff_mask)
                if len(ys) > 0:
                    # Estimate new entity position from the half of changed pixels that now hold non-background tokens
                    prev_centroid = self.agent_centroid
                    new_centroid = (
                        int(round(float(ys.mean()))),
                        int(round(float(xs.mean()))),
                    )
                    self.agent_centroid = new_centroid

                    if prev_centroid is not None and recent_transitions:
                        last_act = recent_transitions[-1].get("action")
                        if last_act:
                            dr = new_centroid[0] - prev_centroid[0]
                            dc = new_centroid[1] - prev_centroid[1]
                            if dr != 0 or dc != 0:
                                self.action_vectors.setdefault(last_act, []).append((dr, dc))

        self.last_grid = arr.copy()
        salient_objects = self._find_salient_objects(pf)

        return {
            "shape": (int(h), int(w)),
            "changed_from_prev": changed_cells,
            "max_delta_seen": self.max_delta_seen,
            "agent_pos": self.agent_centroid,
            "objects": salient_objects,
            "learned_controls": self.get_learned_controls(),
            "available_actions": legal_names,
            "untried_actions": untried,
            "recent_transitions": (recent_transitions or [])[-4:],
        }