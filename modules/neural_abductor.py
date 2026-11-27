# modules/neural_abductor.py

import json
import re
import requests


class NeuralAbductor:
    """
    Domain-agnostic System 1 hypothesis generator backed by local Ollama (/api/chat).
    Disables Qwen 3.5 thinking mode and supports pre-warming into RAM for CPU execution.
    """

    def __init__(
        self,
        model="huihui_ai/qwen3.5-abliterated:4b",
        endpoint="http://127.0.0.1:11434/api/chat",
        timeout=120,
    ):
        self.model = model
        self.endpoint = endpoint
        self.timeout = timeout
        self.hypotheses_log = []

    def reset_memory(self):
        """Tabula Rasa reset: clears prior episode hypotheses."""
        self.hypotheses_log.clear()

    def warmup(self):
        """Preloads the model weights into system RAM before Step 1 begins."""
        try:
            resp = requests.post(
                self.endpoint,
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": "Reply OK"}],
                    "stream": False,
                    "think": False,
                    "keep_alive": "15m",
                    "options": {"num_predict": 4, "num_ctx": 512},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return True
        except Exception:
            return False

    @staticmethod
    def _extract_json(text):
        if not text:
            return None
        cleaned = text.strip()
        try:
            return json.loads(cleaned)
        except Exception:
            pass
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except Exception:
            return None

    @staticmethod
    def _compact_history(recent_transitions):
        if not recent_transitions:
            return "none"
        return ", ".join(
            f"{t.get('action', '?')}->delta:{t.get('changed_cells', '?')}"
            for t in recent_transitions[-3:]
        )

    def propose(self, features, available_actions):
        """
        Proposes a candidate action + optional (x, y) coordinates + hypothesis.
        Returns dict: {"action": str|None, "x": int|None, "y": int|None, "hypothesis": str}
        """
        legal_items = [a for a in (available_actions or []) if a.get("name")]
        legal_names = [a["name"] for a in legal_items]
        complex_names = [a["name"] for a in legal_items if a.get("is_complex")]
        default_action = legal_names[0] if legal_names else None
        h, w = features.get("shape", (6, 6))

        coord_hint = (
            f"For {complex_names}, set integer x in [0,{w-1}], y in [0,{h-1}]; else null."
            if complex_names
            else "Set x and y to null."
        )

        prompt = (
            "Choose ONE legal grid action using LearnedControls (d_row, d_col) to steer AgentPos toward Objects.\n"
            f"Grid:{h}x{w} | AgentPos:{features.get('agent_pos')} | Objects:{features.get('objects', {})}\n"
            f"LearnedControls:{features.get('learned_controls', {})} | Untried:{features.get('untried_actions', [])}\n"
            f"Legal:{legal_names}. {coord_hint}\n"
            'Respond in JSON: {"action":"<LEGAL>","x":null,"y":null,"hypothesis":"<brief steering hypothesis>"}'
        )

        try:
            resp = requests.post(
                self.endpoint,
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "think": False,
                    "format": "json",
                    "keep_alive": "15m",
                    "options": {
                        "temperature": 0.2,
                        "num_predict": 55,
                        "num_ctx": 1024,
                    },
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json() or {}
            raw_text = (data.get("message") or {}).get("content", "") or data.get("response", "")
            parsed = self._extract_json(raw_text) or {}

            chosen_action = parsed.get("action")
            if chosen_action not in legal_names:
                chosen_action = default_action

            x_val = parsed.get("x")
            y_val = parsed.get("y")
            clean_x = int(x_val) if isinstance(x_val, (int, float)) else None
            clean_y = int(y_val) if isinstance(y_val, (int, float)) else None
            hypothesis_text = str(
                parsed.get("hypothesis")
                or f"Testing '{chosen_action}' to observe grid state change."
            ).strip()

            result = {
                "action": chosen_action,
                "x": clean_x,
                "y": clean_y,
                "hypothesis": hypothesis_text,
            }
            self.hypotheses_log.append(result)
            return result

        except Exception as exc:
            fallback = {
                "action": default_action,
                "x": (w // 2) if (default_action in complex_names and w) else None,
                "y": (h // 2) if (default_action in complex_names and h) else None,
                "hypothesis": f"Fallback exploration via '{default_action}' ({type(exc).__name__}).",
            }
            self.hypotheses_log.append(fallback)
            return fallback