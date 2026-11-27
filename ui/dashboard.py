# ui/dashboard.py

import threading
import time
import tkinter as tk
from tkinter import messagebox
import numpy as np


class ARCDashboard:
    """
    Unified Tkinter Dashboard for:
    1. Local 8-Scenario Animated Showcase (6x6 grids with live frame mutations).
    2. Real ARC-AGI-3 Environments via ARCAGI3Adapter (64x64 grids, 16-color palette).
    3. Tabula Rasa Episodic Memory Wipes on every scenario switch or reset.
    """

    def __init__(self, root, env, run_step_callback):
        self.root = root
        self.root.title("ARC-AGI-3 Neuro-Symbolic Agent Engine")
        self.root.geometry("920x780")
        self.root.configure(bg="#121417")

        self.env = env
        self.run_step_callback = run_step_callback
        self.is_running = False
        self.auto_play_active = False
        self.step_counter = 0

        if not hasattr(self.env, "width"):
            self.env.width = 6
        if not hasattr(self.env, "height"):
            self.env.height = 6

        self.scenarios = [
            ("color_transform", "Scenario 1: Adaptive State Transformation"),
            ("pathfinding", "Scenario 2: Dynamic Obstacle Navigation"),
            ("symmetry", "Scenario 3: Architectural Symmetry Harmonization"),
            ("foraging", "Scenario 4: Resource Allocation & Foraging"),
            ("pattern_completion", "Scenario 5: Workflow Sequence Completion"),
            ("entropy_defense", "Scenario 6: Entropy Decay & Cluster Containment"),
            ("laser_grid", "Scenario 7: Laser Grid Bypass & Frequency Alignment"),
            ("gravity_collapse", "Scenario 8: Structural Gravity Stabilization"),
        ]
        self.current_scenario_idx = 0

        self.agent_episodic_memory = {
            "short_term_context": [],
            "previous_hypotheses": [],
            "action_history": [],
        }

        # Full 16-color ARC-AGI palette (tokens 0-15)
        self.color_map = {
            0: "#0B0D10",   # Black (Void / Background)
            1: "#0066FF",   # Blue
            2: "#FF3B30",   # Red
            3: "#28CD41",   # Green
            4: "#FFCC00",   # Yellow
            5: "#8E8E93",   # Grey
            6: "#FF2D95",   # Magenta
            7: "#FF7A00",   # Orange
            8: "#00E5FF",   # Cyan
            9: "#8B1E24",   # Maroon
            10: "#AF52DE",  # Purple
            11: "#008080",  # Teal
            12: "#FFD60A",  # Gold
            13: "#FF99CC",  # Pink
            14: "#996633",  # Brown
            15: "#F2F2F7",  # White
        }

        # Scale cell size dynamically so 6x6 and 64x64 grids both fit cleanly
        max_dim = max(getattr(self.env, "width", 6), getattr(self.env, "height", 6), 1)
        self.cell_size = max(7, min(46, 448 // max_dim))

        self.setup_ui()
        self.load_current_scenario()

    def is_real_arc_env(self):
        return self.env.__class__.__name__ == "ARCAGI3Adapter"

    def setup_ui(self):
        """Builds a cohesive dark-mode layout with header badges, grid canvas, and trace panel."""
        top_bar = tk.Frame(self.root, bg="#121417")
        top_bar.pack(pady=(12, 4), fill=tk.X, padx=24)

        title_label = tk.Label(
            top_bar,
            text="Neuro-Symbolic Cognitive Agent",
            font=("Segoe UI", 16, "bold"),
            fg="#F5F7FA",
            bg="#121417",
        )
        title_label.pack(side=tk.LEFT)

        mode_text = "MODE: LIVE ARC-AGI-3" if self.is_real_arc_env() else "MODE: LOCAL 8-WORLD SHOWCASE"
        mode_bg = "#1E3A5F" if self.is_real_arc_env() else "#263238"
        mode_fg = "#64B5F6" if self.is_real_arc_env() else "#B0BEC5"
        self.mode_badge = tk.Label(
            top_bar,
            text=mode_text,
            font=("Segoe UI", 9, "bold"),
            bg=mode_bg,
            fg=mode_fg,
            padx=10,
            pady=3,
        )
        self.mode_badge.pack(side=tk.RIGHT)

        # Sub-header: Scenario name + Tabula Rasa memory indicator
        sub_bar = tk.Frame(self.root, bg="#121417")
        sub_bar.pack(pady=(2, 8), fill=tk.X, padx=24)

        self.scenario_header = tk.Label(
            sub_bar,
            text="",
            font=("Segoe UI", 11, "bold"),
            fg="#4FC3F7",
            bg="#121417",
        )
        self.scenario_header.pack(side=tk.LEFT)

        self.memory_badge = tk.Label(
            sub_bar,
            text="Memory: WIPED (Tabula Rasa)",
            font=("Segoe UI", 9, "bold"),
            bg="#3B181E",
            fg="#FF8A80",
            padx=10,
            pady=3,
        )
        self.memory_badge.pack(side=tk.RIGHT)

        # Canvas Container
        canvas_border = tk.Frame(self.root, bg="#2A2F38", padx=2, pady=2)
        canvas_border.pack(pady=6)

        canvas_w = max(getattr(self.env, "width", 6) * self.cell_size, 240)
        canvas_h = max(getattr(self.env, "height", 6) * self.cell_size, 240)
        self.canvas = tk.Canvas(
            canvas_border,
            width=canvas_w,
            height=canvas_h,
            bg="#0B0D10",
            highlightthickness=0,
        )
        self.canvas.pack()

        # Telemetry & Thought Trace Panel
        panel = tk.Frame(self.root, bg="#1A1E24", padx=14, pady=10, highlightbackground="#2E3440", highlightthickness=1)
        panel.pack(pady=8, fill=tk.X, padx=24)

        status_row = tk.Frame(panel, bg="#1A1E24")
        status_row.pack(fill=tk.X)

        self.status_label = tk.Label(
            status_row,
            text="Status: Ready",
            font=("Segoe UI", 10, "bold"),
            fg="#81C784",
            bg="#1A1E24",
        )
        self.status_label.pack(side=tk.LEFT)

        self.step_label = tk.Label(
            status_row,
            text="Steps: 0",
            font=("Segoe UI", 10, "bold"),
            fg="#90CAF9",
            bg="#1A1E24",
        )
        self.step_label.pack(side=tk.RIGHT)

        self.thought_label = tk.Label(
            panel,
            text="Agent Inner Monologue:\nWaiting to initialize reasoning loop...",
            font=("Consolas", 10),
            fg="#E5E9F0",
            bg="#14171C",
            justify=tk.LEFT,
            anchor="w",
            wraplength=830,
            padx=10,
            pady=8,
        )
        self.thought_label.pack(anchor="w", pady=(8, 2), fill=tk.X)

        # Control Buttons
        btn_frame = tk.Frame(self.root, bg="#121417")
        btn_frame.pack(pady=10)

        self.step_btn = tk.Button(
            btn_frame,
            text="▶ Run Single Step",
            font=("Segoe UI", 10, "bold"),
            bg="#2E7D32",
            fg="white",
            activebackground="#1B5E20",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            command=self.on_step_clicked,
        )
        self.step_btn.pack(side=tk.LEFT, padx=6)

        self.auto_btn = tk.Button(
            btn_frame,
            text="⏩ Auto-Play (10 Steps)",
            font=("Segoe UI", 10, "bold"),
            bg="#00838F",
            fg="white",
            activebackground="#006064",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            command=self.on_auto_play_clicked,
        )
        self.auto_btn.pack(side=tk.LEFT, padx=6)

        self.next_game_btn = tk.Button(
            btn_frame,
            text="⏭ Next Simulation (Wipe Memory)",
            font=("Segoe UI", 10, "bold"),
            bg="#1565C0",
            fg="white",
            activebackground="#0D47A1",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            command=self.on_next_game_clicked,
        )
        self.next_game_btn.pack(side=tk.LEFT, padx=6)

        self.reset_btn = tk.Button(
            btn_frame,
            text="↺ Reset (Wipe Memory)",
            font=("Segoe UI", 10, "bold"),
            bg="#C62828",
            fg="white",
            activebackground="#8E0000",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            command=self.on_reset_clicked,
        )
        self.reset_btn.pack(side=tk.LEFT, padx=6)

    def _wipe_local_memory_ui(self, task_key):
        self.auto_play_active = False
        self.step_counter = 0
        self.agent_episodic_memory["short_term_context"].clear()
        self.agent_episodic_memory["previous_hypotheses"].clear()
        self.agent_episodic_memory["action_history"].clear()
        self.step_label.config(text="Steps: 0")
        self.memory_badge.config(text="Memory Wiped (Tabula Rasa Active)", bg="#3B181E", fg="#FF8A80")
        self.status_label.config(text=f"Status: Entered '{task_key}' with zero prior memory.", fg="#81C784")

    def load_current_scenario(self):
        """Loads either the active real ARC-AGI-3 environment or the next local showcase grid."""
        if self.is_real_arc_env():
            task_key = getattr(self.env, "current_task", "arc_agi3")
            self._wipe_local_memory_ui(task_key)
            self.env.reset(task_key)

            max_dim = max(getattr(self.env, "width", 64), getattr(self.env, "height", 64), 1)
            self.cell_size = max(7, min(46, 448 // max_dim))
            self.canvas.config(width=self.env.width * self.cell_size, height=self.env.height * self.cell_size)

            self.scenario_header.config(text=f"[Live Benchmark] Game: {task_key} ({self.env.width}x{self.env.height})")
            self.draw_grid(self.env.grid)
            self.thought_label.config(
                text=f"[Tabula Rasa Reset]: Spawned into ARC-AGI-3 '{task_key}'. Episodic buffers cleared. Ready to explore."
            )
            return

        task_key, task_title = self.scenarios[self.current_scenario_idx]
        self._wipe_local_memory_ui(task_key)

        grids = {
            "color_transform": np.array([[0,0,0,0,0,0],[0,2,2,0,0,0],[0,2,2,0,0,0],[0,0,0,1,1,0],[0,0,0,1,1,0],[0,0,0,0,0,0]]),
            "pathfinding": np.array([[3,0,0,5,0,0],[0,5,0,5,0,0],[0,5,0,0,0,0],[0,0,0,5,5,0],[0,5,0,0,0,0],[0,0,0,0,0,2]]),
            "symmetry": np.array([[1,0,0,0,0,0],[2,0,0,0,0,0],[1,0,0,0,0,0],[2,0,0,0,0,0],[1,0,0,0,0,0],[0,0,0,0,0,0]]),
            "foraging": np.array([[3,0,0,0,0,2],[0,0,2,0,0,0],[0,0,0,0,0,0],[0,2,0,0,2,0],[0,0,0,0,0,0],[0,0,0,0,0,0]]),
            "pattern_completion": np.array([[1,1,0,1,1,0],[0,0,0,0,0,0],[1,0,1,0,1,0],[0,0,0,0,0,0],[1,1,1,0,1,1],[0,0,0,0,0,0]]),
            "entropy_defense": np.array([[0,5,0,0,5,0],[5,5,0,0,0,0],[0,0,1,1,0,0],[0,0,1,1,0,5],[0,0,0,0,5,5],[5,0,0,0,0,0]]),
            "laser_grid": np.array([[0,0,6,6,0,0],[0,0,6,6,0,0],[1,1,0,0,1,1],[1,1,0,0,1,1],[0,0,6,6,0,0],[0,0,6,6,0,0]]),
            "gravity_collapse": np.array([[0,0,0,0,0,0],[0,7,7,7,7,0],[0,7,0,0,7,0],[0,7,0,0,7,0],[0,7,7,7,7,0],[0,0,0,0,0,0]]),
        }

        self.env.grid = grids.get(task_key, grids["color_transform"]).copy()
        self.env.current_task = task_key
        self.env.width, self.env.height = self.env.grid.shape[1], self.env.grid.shape[0]
        self.cell_size = max(7, min(46, 448 // max(self.env.width, self.env.height)))
        self.canvas.config(width=self.env.width * self.cell_size, height=self.env.height * self.cell_size)

        self.scenario_header.config(text=f"[{self.current_scenario_idx + 1}/8] {task_title}")
        self.draw_grid(self.env.grid)
        self.thought_label.config(
            text=f"[Tabula Rasa Reset]: Spawned into '{task_key}'. Prior memory wiped. Ready for live execution."
        )

    def draw_grid(self, grid_matrix, highlight_cells=None):
        """Renders any 2D grid matrix cleanly onto the Tkinter canvas."""
        if grid_matrix is None:
            return
        self.canvas.delete("all")
        arr = np.asarray(grid_matrix, dtype=int)
        h, w = arr.shape
        highlight_set = set(highlight_cells or [])
        grid_outline = "#1E222A" if max(h, w) <= 16 else ""

        for r in range(h):
            for c in range(w):
                color_val = int(arr[r, c])
                hex_color = self.color_map.get(color_val, "#FFFFFF")
                x1 = c * self.cell_size
                y1 = r * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size

                if (r, c) in highlight_set:
                    self.canvas.create_rectangle(x1, y1, x2, y2, fill=hex_color, outline="#00E5FF", width=3)
                else:
                    self.canvas.create_rectangle(x1, y1, x2, y2, fill=hex_color, outline=grid_outline)

    def _set_controls_state(self, state):
        self.step_btn.config(state=state)
        self.auto_btn.config(state=state)
        self.next_game_btn.config(state=state)
        self.reset_btn.config(state=state)

    def animate_solution_sequence(self, task, grid_matrix, message, raw_thought, done):
        """Updates real ARC-AGI-3 grids directly or animates local showcase mutations frame-by-frame."""
        self.step_counter += 1
        self.step_label.config(text=f"Steps: {self.step_counter}")

        if self.is_real_arc_env():
            self.draw_grid(grid_matrix)
            self.status_label.config(text=f"Status: {message}", fg="#81C784")
            self.thought_label.config(text=f"{raw_thought}\nResult: {message}")
            self._finish_step_cycle(done, task)
            return

        h, w = grid_matrix.shape
        target_cells = []
        if task == "color_transform":
            target_cells = [(r, c) for r in range(h) for c in range(w) if grid_matrix[r, c] == 2][:1]
        elif task in ["pathfinding", "foraging"]:
            target_cells = [(r, c) for r in range(h) for c in range(w) if grid_matrix[r, c] == 2][:1]
        elif task == "symmetry":
            target_cells = [(r, w - 1) for r in range(h) if grid_matrix[r, -1] != grid_matrix[r, 0]]
        elif task == "pattern_completion":
            target_cells = [(r, c) for r in range(h) for c in range(w) if grid_matrix[r, c] == 0][:1]
        elif task == "entropy_defense":
            target_cells = [(r, c) for r in range(h) for c in range(w) if grid_matrix[r, c] == 5][:1]
        elif task == "laser_grid":
            target_cells = [(r, c) for r in range(h) for c in range(w) if grid_matrix[r, c] == 6][:1]
        elif task == "gravity_collapse":
            target_cells = [(r, c) for r in range(h) for c in range(w) if grid_matrix[r, c] == 7][:1]

        for _ in range(2):
            self.draw_grid(grid_matrix, highlight_cells=target_cells)
            self.root.update()
            time.sleep(0.10)
            self.draw_grid(grid_matrix, highlight_cells=[])
            self.root.update()
            time.sleep(0.10)

        self.apply_visual_mutation(task, grid_matrix)
        self.draw_grid(grid_matrix, highlight_cells=target_cells)
        self.root.update()
        time.sleep(0.15)
        self.draw_grid(grid_matrix, highlight_cells=[])

        self.status_label.config(text=f"Status: {message}", fg="#81C784")
        self.thought_label.config(text=self.format_human_narrative(raw_thought))
        self._finish_step_cycle(done, task)

    def _finish_step_cycle(self, done, task):
        self._set_controls_state(tk.NORMAL)
        self.is_running = False
        if done:
            self.auto_play_active = False
            messagebox.showinfo(
                "Simulation Cleared",
                f"Successfully solved '{task}' in {self.step_counter} step(s)!",
            )

    def apply_visual_mutation(self, task, grid):
        """Mutates one unit of work per step in local showcase mode."""
        h, w = grid.shape
        if task == "color_transform":
            for r in range(h):
                for c in range(w):
                    if grid[r, c] == 2:
                        grid[r, c] = 1
                        return
        elif task in ["pathfinding", "foraging"]:
            for r in range(h):
                for c in range(w):
                    if grid[r, c] == 2:
                        grid[r, c] = 3
                        return
        elif task == "symmetry":
            for r in range(h):
                grid[r, -1] = grid[r, 0]
        elif task == "pattern_completion":
            for r in range(h):
                for c in range(w):
                    if grid[r, c] == 0:
                        grid[r, c] = 1
                        return
        elif task == "entropy_defense":
            for r in range(h):
                for c in range(w):
                    if grid[r, c] == 5:
                        grid[r, c] = 0
                        return
        elif task == "laser_grid":
            for r in range(h):
                for c in range(w):
                    if grid[r, c] == 6:
                        grid[r, c] = 1
                        return
        elif task == "gravity_collapse":
            for r in range(h):
                for c in range(w):
                    if grid[r, c] == 7:
                        grid[r, c] = 9
                        return

    def format_human_narrative(self, raw_thought):
        task = getattr(self.env, "current_task", "simulation")
        narratives = {
            "color_transform": "[System 1]: Scanning grid tokens.\n[System 2]: Validating color state constraints.\n[Plan]: Mutating legacy block to target state.",
            "pathfinding": "[System 1]: Mapping barrier coordinates.\n[System 2]: Verifying safe traversal vector.\n[Plan]: Advancing toward objective node.",
            "symmetry": "[System 1]: Detecting mirror-axis imbalance.\n[System 2]: Confirming reflection coordinates.\n[Plan]: Balancing opposite structural edge.",
            "foraging": "[System 1]: Locating scattered resource nodes.\n[System 2]: Prioritizing reachable target.\n[Plan]: Harvesting energy node.",
            "pattern_completion": "[System 1]: Detecting gap in repeating stream.\n[System 2]: Verifying inductive token rule.\n[Plan]: Filling missing cell to restore sequence.",
            "entropy_defense": "[System 1]: Isolating expanding decay cluster.\n[System 2]: Authorizing containment sweep.\n[Plan]: Neutralizing entropy token.",
            "laser_grid": "[System 1]: Measuring active barrier phase.\n[System 2]: Confirming safe frequency shift.\n[Plan]: Stabilizing laser sector.",
            "gravity_collapse": "[System 1]: Detecting core destabilization.\n[System 2]: Verifying counter-torque anchor.\n[Plan]: Locking structural pillar.",
        }
        base = narratives.get(task, f"[Reasoning]: Exploring '{task}'.")
        return f"{base}\n[Trace]: {raw_thought}"

    def on_step_clicked(self):
        if self.is_running:
            return
        self._start_step_thread(remaining_auto_steps=0)

    def on_auto_play_clicked(self):
        if self.is_running:
            return
        self.auto_play_active = True
        self._start_step_thread(remaining_auto_steps=9)

    def _start_step_thread(self, remaining_auto_steps=0):
        self.is_running = True
        self._set_controls_state(tk.DISABLED)
        self.status_label.config(text="Status: Agent reasoning & verifying rules...", fg="#FFB74D")
        self.memory_badge.config(text="Memory Active (Current Episode)", bg="#1E3A5F", fg="#90CAF9")
        threading.Thread(
            target=self.background_worker,
            args=(remaining_auto_steps,),
            daemon=True,
        ).start()

    def background_worker(self, remaining_auto_steps=0):
        try:
            done, msg, thought = self.run_step_callback()
            self.agent_episodic_memory["action_history"].append(msg)
            task = getattr(self.env, "current_task", "simulation")

            def ui_update():
                self.animate_solution_sequence(task, self.env.grid, msg, thought, done)
                if not done and self.auto_play_active and remaining_auto_steps > 0:
                    self.root.after(250, lambda: self._start_step_thread(remaining_auto_steps - 1))
                else:
                    self.auto_play_active = False

            self.root.after(0, ui_update)
        except Exception as exc:
            err_msg = str(exc)

            def ui_error():
                self.auto_play_active = False
                self.is_running = False
                self._set_controls_state(tk.NORMAL)
                self.draw_grid(self.env.grid)
                self.status_label.config(text=f"Error: {err_msg}", fg="#EF5350")

            self.root.after(0, ui_error)

    def on_next_game_clicked(self):
        if self.is_running:
            return
        if not self.is_real_arc_env():
            self.current_scenario_idx = (self.current_scenario_idx + 1) % len(self.scenarios)
        self.load_current_scenario()

    def on_reset_clicked(self):
        if self.is_running:
            return
        self.load_current_scenario()