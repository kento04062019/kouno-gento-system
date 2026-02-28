"""
河野玄斗システム 【鬼畜モード】 - 勉強監視AI（GUI版）

ペンを置いた瞬間から爆音で「何やってるんですか？勉強してください！」が
無限ループで鳴り続ける。ペンを持って勉強を再開するまで絶対に止まらない。
容赦なし。クールダウンなし。逃げ場なし。
"""

import cv2
import mediapipe as mp_mediapipe
import pygame
import time
import math
import numpy as np
import os
import subprocess
import sys
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

# === パス ===
if getattr(sys, "frozen", False):
    # PyInstallerでパッケージされた場合
    SCRIPT_DIR = os.path.dirname(sys.executable)
    # .app の場合は Contents/MacOS/ にいるので Resources を探す
    resources_dir = os.path.join(os.path.dirname(SCRIPT_DIR), "Resources")
    if os.path.isdir(resources_dir):
        SCRIPT_DIR = resources_dir
else:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

AUDIO_PATH = os.path.join(SCRIPT_DIR, "勉強してください_audio.mp3")


def set_max_system_volume():
    try:
        subprocess.run(
            ["osascript", "-e", "set volume output volume 100"],
            check=True, capture_output=True,
        )
    except Exception:
        pass


class KounoGentoSystem:
    # 監視フェーズ
    PHASE_IDLE = "idle"            # 監視してない
    PHASE_WAITING = "waiting"      # カメラON、手を待っている（まだ叱らない）
    PHASE_MONITORING = "monitoring" # 手が検出されて監視中

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("河野玄斗システム【鬼畜モード】")
        self.root.configure(bg="#1a1a2e")
        self.root.resizable(False, False)

        # --- 設定値 ---
        self.idle_seconds = tk.DoubleVar(value=0.5)
        self.sensitivity = tk.DoubleVar(value=0.008)
        self.volume = tk.DoubleVar(value=1.0)
        self.force_max_vol = tk.BooleanVar(value=True)
        self.hand_gone_grace = tk.DoubleVar(value=3.0)  # 手がフレーム外に出た時の猶予

        # --- 状態 ---
        self.running = False
        self.phase = self.PHASE_IDLE
        self.is_studying = True
        self.is_scolding = False
        self.scold_count = 0
        self.scold_start_time = 0
        self.total_scold_seconds = 0
        self.total_study_seconds = 0
        self.session_start_time = 0
        self.prev_landmarks = None
        self.last_movement_time = 0
        self.last_hand_seen_time = 0  # 最後に手が見えた時刻
        self.cap = None

        # pygame
        pygame.mixer.init()
        self.sound = pygame.mixer.Sound(AUDIO_PATH)

        # MediaPipe
        self.mp_hands = mp_mediapipe.solutions.hands
        self.mp_drawing = mp_mediapipe.solutions.drawing_utils
        self.hands = None

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        main = tk.Frame(self.root, bg="#1a1a2e")
        main.pack(padx=10, pady=10)

        # === タイトル ===
        title_frame = tk.Frame(main, bg="#1a1a2e")
        title_frame.pack(fill="x", pady=(0, 8))
        tk.Label(
            title_frame, text="河野玄斗システム",
            font=("Helvetica", 24, "bold"), fg="#e94560", bg="#1a1a2e",
        ).pack(side="left")
        tk.Label(
            title_frame, text="【鬼畜モード】",
            font=("Helvetica", 14, "bold"), fg="#ff6b6b", bg="#1a1a2e",
        ).pack(side="left", padx=(8, 0), pady=(8, 0))

        # === カメラプレビュー ===
        cam_frame = tk.Frame(main, bg="#0f3460", bd=2, relief="ridge")
        cam_frame.pack(fill="x", pady=(0, 8))
        self.canvas = tk.Canvas(
            cam_frame, width=640, height=400, bg="#16213e", highlightthickness=0,
        )
        self.canvas.pack()
        self.canvas.create_text(
            320, 200, text="カメラ待機中...\n「監視開始」を押してください",
            fill="#555", font=("Helvetica", 16), justify="center",
        )

        # === ステータスバー ===
        self.status_frame = tk.Frame(main, bg="#16213e", bd=1, relief="sunken")
        self.status_frame.pack(fill="x", pady=(0, 8))
        self.status_label = tk.Label(
            self.status_frame, text="待機中",
            font=("Helvetica", 16, "bold"), fg="#888", bg="#16213e", pady=8,
        )
        self.status_label.pack(fill="x")

        style = ttk.Style()
        style.theme_use("default")
        style.configure(
            "danger.Horizontal.TProgressbar",
            troughcolor="#16213e", background="#e94560", thickness=8,
        )
        self.progress = ttk.Progressbar(
            self.status_frame, style="danger.Horizontal.TProgressbar",
            maximum=100, value=0,
        )
        self.progress.pack(fill="x", padx=4, pady=(0, 4))

        # === 統計パネル ===
        stats_frame = tk.Frame(main, bg="#16213e", bd=1, relief="sunken")
        stats_frame.pack(fill="x", pady=(0, 8))
        stats_inner = tk.Frame(stats_frame, bg="#16213e")
        stats_inner.pack(fill="x", padx=12, pady=8)

        self.stat_labels = {}
        for key, label, default, color in [
            ("scold_count", "叱られた回数", "0 回", "#e94560"),
            ("scold_time", "叱られた合計時間", "0 秒", "#ff6b6b"),
            ("study_time", "勉強した時間", "0 秒", "#0cca4a"),
            ("session_time", "セッション時間", "0:00", "#53a8b6"),
        ]:
            col = tk.Frame(stats_inner, bg="#16213e")
            col.pack(side="left", expand=True, fill="x")
            tk.Label(col, text=label, font=("Helvetica", 9), fg="#888", bg="#16213e").pack()
            self.stat_labels[key] = tk.Label(
                col, text=default, font=("Helvetica", 16, "bold"), fg=color, bg="#16213e",
            )
            self.stat_labels[key].pack()

        # === 設定パネル ===
        settings_frame = tk.LabelFrame(
            main, text=" 設定 ", font=("Helvetica", 11, "bold"),
            fg="#aaa", bg="#16213e", bd=1,
        )
        settings_frame.pack(fill="x", pady=(0, 8))
        settings_inner = tk.Frame(settings_frame, bg="#16213e")
        settings_inner.pack(fill="x", padx=12, pady=8)

        # 発動猶予
        self._add_slider(
            settings_inner, "発動までの猶予:", self.idle_seconds,
            0.3, 5.0, 0.1, "0.5秒", lambda v: f"{float(v):.1f}秒",
        )
        # 感度
        self._add_slider(
            settings_inner, "感度（低=厳しい）:", self.sensitivity,
            0.002, 0.03, 0.001, "0.008", lambda v: f"{float(v):.3f}",
        )
        # 手がフレーム外の猶予
        self._add_slider(
            settings_inner, "手が消えた時の猶予:", self.hand_gone_grace,
            1.0, 10.0, 0.5, "3.0秒", lambda v: f"{float(v):.1f}秒",
        )
        # 音量
        self._add_slider(
            settings_inner, "音量:", self.volume,
            0.1, 1.0, 0.05, "100%", lambda v: f"{int(float(v)*100)}%",
        )

        # 爆音チェック
        row = tk.Frame(settings_inner, bg="#16213e")
        row.pack(fill="x", pady=2)
        tk.Checkbutton(
            row, text="システム音量を強制的に最大にする（爆音モード）",
            variable=self.force_max_vol, fg="#ccc", bg="#16213e",
            selectcolor="#0f3460", activebackground="#16213e",
            activeforeground="#ccc", font=("Helvetica", 11),
        ).pack(side="left")

        # === ボタン ===
        btn_frame = tk.Frame(main, bg="#1a1a2e")
        btn_frame.pack(fill="x")
        self.start_btn = tk.Button(
            btn_frame, text="監視開始",
            font=("Helvetica", 14, "bold"),
            fg="white", bg="#e94560", activebackground="#c23152",
            bd=0, padx=20, pady=10, command=self._toggle_monitoring,
        )
        self.start_btn.pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.reset_btn = tk.Button(
            btn_frame, text="リセット",
            font=("Helvetica", 14, "bold"),
            fg="white", bg="#0f3460", activebackground="#0a2647",
            bd=0, padx=20, pady=10, command=self._reset_stats,
        )
        self.reset_btn.pack(side="right", expand=True, fill="x", padx=(4, 0))

        tk.Label(
            main, text="何やってるんですか？勉強してください！",
            font=("Helvetica", 10), fg="#555", bg="#1a1a2e",
        ).pack(pady=(8, 0))

    def _add_slider(self, parent, label_text, variable, from_, to, resolution, default_text, fmt_func):
        row = tk.Frame(parent, bg="#16213e")
        row.pack(fill="x", pady=2)
        tk.Label(row, text=label_text, fg="#ccc", bg="#16213e", font=("Helvetica", 11)).pack(side="left")
        display = tk.Label(
            row, text=default_text, fg="#e94560", bg="#16213e",
            font=("Helvetica", 11, "bold"), width=6,
        )
        display.pack(side="right")
        scale = tk.Scale(
            row, from_=from_, to=to, resolution=resolution, orient="horizontal",
            variable=variable, bg="#16213e", fg="#ccc",
            highlightthickness=0, troughcolor="#0f3460", activebackground="#e94560",
            showvalue=False, command=lambda v, d=display, f=fmt_func: d.config(text=f(v)),
        )
        scale.pack(side="right", fill="x", expand=True, padx=(8, 8))

    def _toggle_monitoring(self):
        if self.running:
            self._stop_monitoring()
        else:
            self._start_monitoring()

    def _start_monitoring(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.status_label.config(text="カメラが開けません！", fg="#e94560")
            return

        self.hands = self.mp_hands.Hands(
            static_image_mode=False, max_num_hands=2,
            min_detection_confidence=0.5, min_tracking_confidence=0.5,
        )

        self.running = True
        self.phase = self.PHASE_WAITING  # まず手を待つフェーズ
        self.is_studying = True
        self.is_scolding = False
        self.prev_landmarks = None
        self.last_movement_time = time.time()
        self.last_hand_seen_time = time.time()
        self.session_start_time = time.time()

        self.start_btn.config(text="監視停止", bg="#c23152")
        self.status_label.config(
            text="手をカメラに映してください... 準備中",
            fg="#53a8b6",
        )

        self._update_camera()

    def _stop_monitoring(self):
        self.running = False
        self.phase = self.PHASE_IDLE
        if self.is_scolding:
            self.sound.stop()
            self.is_scolding = False

        if self.cap:
            self.cap.release()
            self.cap = None
        if self.hands:
            self.hands.close()
            self.hands = None

        self.start_btn.config(text="監視開始", bg="#e94560")
        self.status_label.config(text="停止中", fg="#888")
        self.status_frame.config(bg="#16213e")
        self.progress["value"] = 0

        self.canvas.delete("all")
        self.canvas.create_text(
            320, 200, text="監視停止中\n「監視開始」を押してください",
            fill="#555", font=("Helvetica", 16), justify="center",
        )

    def _reset_stats(self):
        self.scold_count = 0
        self.total_scold_seconds = 0
        self.total_study_seconds = 0
        self.session_start_time = time.time()
        self._update_stats_display()

    def _update_camera(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.root.after(33, self._update_camera)
            return

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        now = time.time()
        idle_duration = now - self.last_movement_time
        hand_detected_now = results.multi_hand_landmarks is not None
        threshold = self.sensitivity.get()
        idle_limit = self.idle_seconds.get()
        grace = self.hand_gone_grace.get()
        h, w, _ = frame.shape

        # ==========================================
        # フェーズ1: WAITING - 手が来るのを待つ（叱らない）
        # ==========================================
        if self.phase == self.PHASE_WAITING:
            if hand_detected_now:
                # 手が検出された → 監視フェーズへ移行
                self.phase = self.PHASE_MONITORING
                self.last_movement_time = now
                self.last_hand_seen_time = now
                self.prev_landmarks = None
                self.is_studying = True

                # 最初のランドマークを記録
                current_landmarks = []
                for hand_lm in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(frame, hand_lm, self.mp_hands.HAND_CONNECTIONS)
                    for lm in hand_lm.landmark:
                        current_landmarks.append([lm.x, lm.y, lm.z])
                self.prev_landmarks = np.array(current_landmarks)
            else:
                # まだ手が見えない → 待機表示
                cv2.putText(
                    frame, "Show your hands to start...",
                    (w // 2 - 220, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (83, 168, 182), 2,
                )
                self.status_label.config(
                    text="手をカメラに映してください... 準備中", fg="#53a8b6",
                )
                self.progress["value"] = 0

            self._render_frame(frame)
            self.root.after(33, self._update_camera)
            return

        # ==========================================
        # フェーズ2: MONITORING - 監視中
        # ==========================================
        if hand_detected_now:
            self.last_hand_seen_time = now

            current_landmarks = []
            for hand_lm in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(frame, hand_lm, self.mp_hands.HAND_CONNECTIONS)
                for lm in hand_lm.landmark:
                    current_landmarks.append([lm.x, lm.y, lm.z])
            current_landmarks = np.array(current_landmarks)

            if self.prev_landmarks is not None and len(current_landmarks) == len(self.prev_landmarks):
                movement = np.mean(np.abs(current_landmarks - self.prev_landmarks))

                if movement > threshold:
                    # 手が動いている = 勉強中
                    self.last_movement_time = now
                    self.is_studying = True
                    if self.is_scolding:
                        self.sound.stop()
                        self.is_scolding = False
                else:
                    if idle_duration > idle_limit:
                        self.is_studying = False

            self.prev_landmarks = current_landmarks

        else:
            # 手がフレーム外
            time_since_hand_gone = now - self.last_hand_seen_time
            if time_since_hand_gone > grace:
                # 猶予を過ぎた → サボり判定
                self.is_studying = False
            # else: まだ猶予内 → 今のステータスを維持
            self.prev_landmarks = None

        # === 鬼畜モード：叱り制御 ===
        if not self.is_studying and idle_duration > idle_limit:
            if not self.is_scolding:
                self.is_scolding = True
                self.scold_start_time = now
                self.scold_count += 1
                self.sound.set_volume(self.volume.get())
                if self.force_max_vol.get():
                    set_max_system_volume()
                self.sound.play(loops=-1)

        # === 統計更新 ===
        if self.is_studying:
            self.total_study_seconds += 1 / 30
        if self.is_scolding:
            self.total_scold_seconds += 1 / 30

        # === UI更新 ===
        if self.is_scolding:
            scold_dur = now - self.scold_start_time
            flash = int(abs(math.sin(now * 5)) * 100)
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (255, 0, 0), -1)
            cv2.addWeighted(overlay, flash / 255.0, frame, 1 - flash / 255.0, 0, frame)
            cv2.putText(
                frame, "BENKYOU SHITE KUDASAI !!!",
                (w // 2 - 250, h // 2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3,
            )
            cv2.putText(
                frame, f"{scold_dur:.0f}s... Pick up your pen!",
                (w // 2 - 180, h // 2 + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )
            self.status_label.config(
                text=f"何やってるんですか？勉強してください！！！ ({scold_dur:.0f}秒)",
                fg="#e94560",
            )
            self.progress["value"] = 100
            self.status_frame.config(bg="#3a0a0a")

        elif self.is_studying:
            self.status_label.config(text="勉強中... GOOD", fg="#0cca4a")
            self.progress["value"] = 0
            self.status_frame.config(bg="#16213e")

        elif not hand_detected_now:
            time_since_gone = now - self.last_hand_seen_time
            remaining_grace = max(0, grace - time_since_gone)
            cv2.putText(
                frame, "!? WHERE ARE YOUR HANDS !?",
                (w // 2 - 220, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2,
            )
            progress_val = min(time_since_gone / grace * 100, 100)
            self.progress["value"] = progress_val
            self.status_label.config(
                text=f"手が見えません... 猶予 {remaining_grace:.1f}秒",
                fg="#ff6b6b",
            )
            self.status_frame.config(bg="#16213e")

        else:
            remaining = max(0, idle_limit - idle_duration)
            progress_val = min(idle_duration / idle_limit * 100, 100)
            self.progress["value"] = progress_val
            self.status_label.config(
                text=f"サボり検知... 発動まで {remaining:.1f}秒",
                fg="#ff9f43",
            )
            self.status_frame.config(bg="#16213e")

        self._update_stats_display()
        self._render_frame(frame)
        self.root.after(33, self._update_camera)

    def _render_frame(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (640, 400))
        img = Image.fromarray(frame_resized)
        imgtk = ImageTk.PhotoImage(image=img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=imgtk)
        self.canvas._imgtk = imgtk

    def _update_stats_display(self):
        self.stat_labels["scold_count"].config(text=f"{self.scold_count} 回")
        self.stat_labels["scold_time"].config(text=f"{self.total_scold_seconds:.0f} 秒")
        self.stat_labels["study_time"].config(text=f"{self.total_study_seconds:.0f} 秒")
        if self.session_start_time > 0:
            elapsed = time.time() - self.session_start_time
            mins, secs = divmod(int(elapsed), 60)
            hours, mins = divmod(mins, 60)
            if hours > 0:
                self.stat_labels["session_time"].config(text=f"{hours}:{mins:02d}:{secs:02d}")
            else:
                self.stat_labels["session_time"].config(text=f"{mins}:{secs:02d}")

    def _on_close(self):
        self._stop_monitoring()
        pygame.mixer.quit()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = KounoGentoSystem()
    app.run()
