"""
河野玄斗システム 【鬼畜モード】 - 勉強監視AI（macOS対応版）

ペンを持っていないと即座に「何やってるんですか？勉強してください！」が
無限ループで鳴り続ける。ペンを握って勉強を再開するまで絶対に止まらない。
容赦なし。クールダウンなし。逃げ場なし。

判定: YOLOv8物体検出 + MediaPipe Hands のハイブリッド。
  ペンが映っている + 手の近くにある → OK（勉強中）
  ペンが映っていない / 手にペンがない → 河野玄斗発動

操作:
  q: 終了
  s: 監視 開始/停止
  c: カメラ切り替え（Mac内蔵 / iPhone / IPカメラ）
  r: 統計リセット
  1/2: 発動猶予 -/+
  3/4: (未使用)
  5/6: 手消え猶予 -/+

スマホカメラ接続方法:
  方法1: Continuity Camera（iPhone + macOS Ventura以降）
    → iPhoneを近くに置くだけで自動認識。cキーで切り替え。
  方法2: IPカメラアプリ
    → スマホに「IPCamera」等をインストール → 同じWiFiに接続
    → 起動時に --ip オプションでURL指定
    → 例: python3 勉強監視システム.py --ip http://192.168.1.10:8080/video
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
import argparse
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

# === パス ===
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_PATH = os.path.join(SCRIPT_DIR, "勉強してください_audio.mp3")
VIDEO_PATH = os.path.join(SCRIPT_DIR, "勉強してください_clip.mp4")
WINDOW_NAME = "河野玄斗システム【鬼畜モード】"
VIDEO_WINDOW = "河野玄斗【勉強してください】"

# === 日本語フォント ===
_FONT_PATH = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"
_font_cache = {}


def _get_font(size):
    if size not in _font_cache:
        try:
            _font_cache[size] = ImageFont.truetype(_FONT_PATH, size)
        except Exception:
            _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]


def set_max_system_volume():
    try:
        subprocess.run(
            ["osascript", "-e", "set volume output volume 100"],
            check=True, capture_output=True,
        )
    except Exception:
        pass


def draw_text_jp(frame, text, pos, scale=0.6, color=(255, 255, 255), thickness=1):
    """PILを使って日本語テキストをフレームに描画"""
    font_size = int(scale * 30)
    font = _get_font(font_size)
    # OpenCV BGR → PIL RGB
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    # colorはBGRなのでRGBに変換
    rgb_color = (color[2], color[1], color[0])
    draw.text(pos, text, font=font, fill=rgb_color)
    # PIL RGB → OpenCV BGR
    result = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    frame[:] = result


def _lm_dist(a, b):
    """2つのランドマーク間の距離"""
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


def _finger_extended(lm, mcp_idx, pip_idx, tip_idx, wrist, hand_size):
    """指が伸びているか判定（TIP→MCP距離 / hand_size）"""
    return _lm_dist(lm[tip_idx], lm[mcp_idx]) / hand_size


def detect_pen_grip(hand_landmarks, pen_visible=True):
    """手のポーズからペン握りを判定。

    ペングリップの特徴:
    - 人差し指が完全には握り込まない（ペンが邪魔するので）
    - 親指が外に伸びてペンを押さえる

    マイナス判定（がっつり減点）:
    - 全指が開いている（パー）→ 確実にペン持ってない
    - 全指が握り込まれている（グー）→ ペン持ってない
    - 中指・薬指・小指が全部伸びている → ペン握りではない
    - 親指と人差し指が大きく離れている → 挟んでいない
    - 指差し（人差し指だけピン）→ 勉強してない
    - ピース → 勉強してない
    - サムズアップ → 勉強してない
    - YOLOでペンが全く映ってない → そもそもペンがない

    Args:
        hand_landmarks: MediaPipeの手ランドマーク
        pen_visible: YOLOでペンらしき物体がフレーム内に映っているか

    Returns: confidence (0.0 - 1.0、マイナスは0にクランプ)
    """
    lm = hand_landmarks.landmark

    wrist = lm[0]
    middle_mcp = lm[9]
    hand_size = _lm_dist(wrist, middle_mcp)
    if hand_size < 0.01:
        return 0.0

    thumb_tip = lm[4]
    index_tip = lm[8]
    index_mcp = lm[5]
    index_pip = lm[6]

    # 各指の伸び具合を計算
    index_ext = _finger_extended(lm, 5, 6, 8, wrist, hand_size)     # 人差し指
    middle_ext = _finger_extended(lm, 9, 10, 12, wrist, hand_size)  # 中指
    ring_ext = _finger_extended(lm, 13, 14, 16, wrist, hand_size)   # 薬指
    pinky_ext = _finger_extended(lm, 17, 18, 20, wrist, hand_size)  # 小指
    thumb_ext = _lm_dist(thumb_tip, wrist) / hand_size              # 親指

    # 親指-人差し指のピンチ距離
    thumb_index_d = _lm_dist(thumb_tip, index_tip) / hand_size

    # 指の曲げ判定用しきい値
    OPEN = 0.55   # これ以上 → 伸びてる
    CLOSED = 0.3  # これ以下 → 握ってる

    confidence = 0.0

    # === プラス条件 ===

    # 親指と人差し指が適度に近い（ペンを挟んでる感じ）
    if 0.05 < thumb_index_d < 0.8:
        confidence += 0.25

    # 人差し指がグーほど握り込んでいない
    if index_ext > 0.45:
        confidence += 0.35
    elif index_ext > 0.35:
        confidence += 0.15

    # 親指が外に伸びている
    if thumb_ext > 0.65:
        confidence += 0.25
    elif thumb_ext > 0.5:
        confidence += 0.10

    # 人差し指が少し曲がっている（完全パーではない）
    index_bent = index_tip.y > index_pip.y
    if index_bent:
        confidence += 0.15

    # === マイナス条件（がっつり減点） ===

    # パー: 全指が開いている → 確実にペン持ってない → 即死
    all_extended = (index_ext > OPEN and middle_ext > OPEN
                    and ring_ext > OPEN and pinky_ext > OPEN)
    if all_extended:
        confidence -= 0.8

    # グー: 全指が握り込み → ペンじゃなく拳
    all_curled = (index_ext < CLOSED and middle_ext < CLOSED
                  and ring_ext < CLOSED and pinky_ext < CLOSED)
    if all_curled:
        confidence -= 0.7

    # 指差し: 人差し指だけピンと伸びて他は閉じ → 勉強してない
    pointing = (index_ext > OPEN and middle_ext < CLOSED
                and ring_ext < CLOSED and pinky_ext < CLOSED)
    if pointing:
        confidence -= 0.7

    # ピース: 人差し指と中指だけ伸びて他は閉じ → 勉強してない
    peace = (index_ext > OPEN and middle_ext > OPEN
             and ring_ext < CLOSED and pinky_ext < CLOSED)
    if peace:
        confidence -= 0.7

    # サムズアップ: 親指だけ伸びて他は全部閉じ → 勉強してない
    thumbs_up = (thumb_ext > 0.7 and index_ext < CLOSED
                 and middle_ext < CLOSED and ring_ext < CLOSED
                 and pinky_ext < CLOSED)
    if thumbs_up:
        confidence -= 0.7

    # 中指・薬指・小指が全部伸びている → ペン握りでは普通ありえない
    three_finger_open = (middle_ext > 0.5 and ring_ext > 0.5 and pinky_ext > 0.5)
    if three_finger_open:
        confidence -= 0.4

    # 親指と人差し指が離れすぎ → 何も挟んでいない
    if thumb_index_d > 1.0:
        confidence -= 0.4

    # YOLOでペンが画面内に1本も映ってない → そもそもペンがないのにグリップ判定はおかしい
    if not pen_visible:
        confidence -= 0.3

    return max(0.0, min(1.0, confidence))


def detect_pen_yolo(yolo_results, hand_landmarks_list, frame_w, frame_h):
    """YOLOv8でペン（細長い物体）を検出し、手の近くにあるか判定。

    COCO学習済みモデルに "pen" クラスはないが、
    toothbrush(79), knife(43) がペンに似た形状で検出されやすい。

    Returns: (pen_near_hand: bool, pen_detected: bool, pen_boxes: list)
    """
    # ペンっぽい物体のクラスID (COCO)
    PEN_LIKE_CLASSES = {79, 43, 76}  # toothbrush, knife, scissors

    pen_boxes = []
    if yolo_results and len(yolo_results) > 0:
        for r in yolo_results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if cls_id in PEN_LIKE_CLASSES and conf > 0.25:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    pen_boxes.append((x1, y1, x2, y2, conf, cls_id))

    pen_detected = len(pen_boxes) > 0

    if not pen_detected or not hand_landmarks_list:
        return False, pen_detected, pen_boxes

    # 手のランドマークの近くにペンがあるか判定
    for hand_lm in hand_landmarks_list:
        # 手の中心（人差し指の付け根あたり）
        lm = hand_lm.landmark
        hand_cx = lm[9].x * frame_w
        hand_cy = lm[9].y * frame_h
        # 指先も考慮
        tips = [lm[4], lm[8], lm[12]]  # 親指, 人差し指, 中指

        for (x1, y1, x2, y2, conf, cls_id) in pen_boxes:
            # ペンのバウンディングボックスを少し拡大して判定
            margin = max(x2 - x1, y2 - y1) * 0.5
            ex1, ey1 = x1 - margin, y1 - margin
            ex2, ey2 = x2 + margin, y2 + margin

            # 手の中心がペンの拡大領域内にあるか
            if ex1 <= hand_cx <= ex2 and ey1 <= hand_cy <= ey2:
                return True, True, pen_boxes

            # 指先のどれかがペンの拡大領域内にあるか
            for tip in tips:
                tx, ty = tip.x * frame_w, tip.y * frame_h
                if ex1 <= tx <= ex2 and ey1 <= ty <= ey2:
                    return True, True, pen_boxes

    return False, True, pen_boxes


def detect_available_cameras():
    """利用可能なカメラを検出"""
    cameras = []
    for i in range(5):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            # カメラ名を取得（OpenCVでは取れないのでインデックスで表示）
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cameras.append((i, f"Camera {i} ({w}x{h})"))
            cap.release()
    return cameras


def main():
    # === 引数パース ===
    parser = argparse.ArgumentParser(description="河野玄斗システム【鬼畜モード】")
    parser.add_argument("--ip", type=str, default=None,
                        help="IPカメラのURL (例: http://192.168.1.10:8080/video)")
    parser.add_argument("--camera", type=int, default=0,
                        help="カメラ番号 (デフォルト: 0)")
    args = parser.parse_args()

    # === 設定 ===
    idle_seconds = 0.5          # ペン離してから発動までの猶予
    grip_threshold = 0.5        # グリップ信頼度の閾値（緩めに設定）
    hand_gone_grace = 3.0       # 手が消えてから発動までの猶予
    volume = 1.0
    force_max_vol = False

    # カメラソース管理
    camera_sources = []
    available = detect_available_cameras()
    for idx, name in available:
        camera_sources.append({"type": "local", "index": idx, "name": name})
    if args.ip:
        camera_sources.append({"type": "ip", "url": args.ip, "name": f"IP Camera ({args.ip})"})
    current_camera_idx = 0
    # --cameraで指定されたインデックスがあればそれを使う
    for i, src in enumerate(camera_sources):
        if src.get("index") == args.camera:
            current_camera_idx = i
            break

    # === 状態 ===
    PHASE_IDLE = "idle"
    PHASE_WAITING = "waiting"
    PHASE_MONITORING = "monitoring"

    phase = PHASE_IDLE
    pen_held = False            # ペンを握っているか
    is_scolding = False
    scold_count = 0
    scold_start_time = 0
    total_scold_seconds = 0.0
    total_study_seconds = 0.0
    session_start_time = 0
    last_pen_held_time = 0      # 最後にペンを検出した時刻
    last_hand_seen_time = 0
    last_frame_time = time.time()
    video_cap = None              # 河野玄斗動画のキャプチャ
    video_fps = 30                # 動画のFPS

    # === 初期化 ===
    print("=" * 50)
    print("  河野玄斗システム【鬼畜モード】")
    print("  macOS対応版")
    print("=" * 50)
    print()
    print("操作キー:")
    print("  s: 監視 開始/停止")
    print("  c: カメラ切り替え")
    print("  q: 終了")
    print("  r: 統計リセット")
    print("  1/2: 発動猶予 -/+")
    print("  3/4: グリップ感度 厳しく/緩く")
    print("  5/6: 手消え猶予 -/+")
    print()
    print("判定: YOLOv8でペン物体検出 → 手の近くにペン → OK / それ以外 → 河野玄斗発動")
    print()
    print(f"[カメラ] {len(camera_sources)}台検出:")
    for i, src in enumerate(camera_sources):
        marker = " ←" if i == current_camera_idx else ""
        print(f"  [{i}] {src['name']}{marker}")
    print()

    pygame.mixer.init()
    sound = pygame.mixer.Sound(AUDIO_PATH)
    sound.set_volume(volume)

    # YOLO物体検出モデル（ペン検出用）
    print("[AI] YOLOv8モデル読み込み中...")
    yolo_model = YOLO("yolov8n.pt")
    print("[AI] YOLOv8 準備完了！")

    mp_hands = mp_mediapipe.solutions.hands
    mp_drawing = mp_mediapipe.solutions.drawing_utils

    cap = None
    hands = None

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

    # 初期画面
    blank = np.zeros((500, 800, 3), dtype=np.uint8)
    blank[:] = (30, 26, 26)
    draw_text_jp(blank, "河野玄斗システム【鬼畜モード】", (150, 170), 1.2, (89, 69, 233), 2)
    draw_text_jp(blank, "Sキーで監視開始", (280, 260), 0.8, (150, 150, 150), 1)
    draw_text_jp(blank, "Qキーで終了", (300, 310), 0.8, (150, 150, 150), 1)
    cv2.imshow(WINDOW_NAME, blank)

    try:
        while True:
            now = time.time()
            dt = now - last_frame_time
            last_frame_time = now

            key = cv2.waitKey(33) & 0xFF

            # === キー操作 ===
            if key == ord("q"):
                break
            elif key == ord("c"):
                if len(camera_sources) > 1:
                    # カメラ切り替え
                    old_idx = current_camera_idx
                    current_camera_idx = (current_camera_idx + 1) % len(camera_sources)
                    src = camera_sources[current_camera_idx]
                    print(f"[カメラ] {camera_sources[old_idx]['name']} → {src['name']}")
                    if phase != PHASE_IDLE and cap:
                        # 稼働中なら再接続
                        if is_scolding:
                            sound.stop()
                            is_scolding = False
                            if video_cap:
                                video_cap.release()
                                video_cap = None
                            cv2.destroyWindow(VIDEO_WINDOW)
                        cap.release()
                        if src["type"] == "ip":
                            cap = cv2.VideoCapture(src["url"])
                        else:
                            cap = cv2.VideoCapture(src["index"])
                        if not cap.isOpened():
                            print(f"[エラー] {src['name']} が開けません。元に戻します")
                            current_camera_idx = old_idx
                            old_src = camera_sources[old_idx]
                            if old_src["type"] == "ip":
                                cap = cv2.VideoCapture(old_src["url"])
                            else:
                                cap = cv2.VideoCapture(old_src["index"])
                        else:
                            pen_held = False
                            last_pen_held_time = now
                            last_hand_seen_time = now
                            phase = PHASE_WAITING
                            print(f"[カメラ] 切り替え完了。ペンを持ってください")
                else:
                    print("[カメラ] カメラが1台しかありません")

            elif key == ord("s"):
                if phase == PHASE_IDLE:
                    # 監視開始 - 選択中のカメラソースを使う
                    src = camera_sources[current_camera_idx] if camera_sources else None
                    if src is None:
                        print("[エラー] 利用可能なカメラがありません")
                        continue
                    if src["type"] == "ip":
                        cap = cv2.VideoCapture(src["url"])
                    else:
                        cap = cv2.VideoCapture(src["index"])
                    if not cap.isOpened():
                        print(f"[エラー] {src['name']} が開けません")
                        continue
                    hands = mp_hands.Hands(
                        static_image_mode=False, max_num_hands=2,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5,
                    )
                    phase = PHASE_WAITING
                    pen_held = False
                    is_scolding = False
                    last_pen_held_time = now
                    last_hand_seen_time = now
                    session_start_time = now
                    print(f"[起動] 監視開始！カメラ: {src['name']} ペンを持ってください")
                else:
                    # 監視停止
                    if is_scolding:
                        sound.stop()
                        is_scolding = False
                    if video_cap:
                        video_cap.release()
                        video_cap = None
                    cv2.destroyWindow(VIDEO_WINDOW)
                    if cap:
                        cap.release()
                        cap = None
                    if hands:
                        hands.close()
                        hands = None
                    phase = PHASE_IDLE
                    print("[停止] 監視停止")

                    blank = np.zeros((500, 800, 3), dtype=np.uint8)
                    blank[:] = (30, 26, 26)
                    draw_text_jp(blank, "監視停止中", (280, 220), 1.2, (100, 100, 100), 2)
                    draw_text_jp(blank, "Sキーで再開", (300, 280), 0.8, (150, 150, 150), 1)
                    cv2.imshow(WINDOW_NAME, blank)
                    continue

            elif key == ord("r"):
                scold_count = 0
                total_scold_seconds = 0.0
                total_study_seconds = 0.0
                session_start_time = now
                print("[リセット] 統計をリセットしました")

            elif key == ord("1"):
                idle_seconds = max(0.1, idle_seconds - 0.1)
                print(f"[設定] 発動猶予: {idle_seconds:.1f}秒")
            elif key == ord("2"):
                idle_seconds = min(10.0, idle_seconds + 0.1)
                print(f"[設定] 発動猶予: {idle_seconds:.1f}秒")
            elif key == ord("3"):
                grip_threshold = min(0.9, grip_threshold + 0.1)
                print(f"[設定] グリップ閾値: {grip_threshold:.1f} (厳しく)")
            elif key == ord("4"):
                grip_threshold = max(0.1, grip_threshold - 0.1)
                print(f"[設定] グリップ閾値: {grip_threshold:.1f} (緩く)")
            elif key == ord("5"):
                hand_gone_grace = max(0.5, hand_gone_grace - 0.5)
                print(f"[設定] 手消え猶予: {hand_gone_grace:.1f}秒")
            elif key == ord("6"):
                hand_gone_grace = min(30.0, hand_gone_grace + 0.5)
                print(f"[設定] 手消え猶予: {hand_gone_grace:.1f}秒")

            # === IDLEなら待機 ===
            if phase == PHASE_IDLE:
                continue

            # === カメラ読み取り ===
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            hand_detected_now = results.multi_hand_landmarks is not None
            pen_not_held_duration = now - last_pen_held_time

            # === YOLO物体検出（ペン検出） ===
            yolo_results = yolo_model(frame, verbose=False, conf=0.25)
            hand_lm_list = results.multi_hand_landmarks if hand_detected_now else []
            pen_near_hand, pen_detected, pen_boxes = detect_pen_yolo(
                yolo_results, hand_lm_list, w, h
            )

            # === 手のグリップ検出（フォールバック） ===
            grip_ok = False
            best_grip_conf = 0.0
            if hand_detected_now:
                for hand_lm in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)
                    gc = detect_pen_grip(hand_lm, pen_visible=pen_detected)
                    best_grip_conf = max(best_grip_conf, gc)
                    if gc >= grip_threshold:
                        grip_ok = True

            # === ハイブリッド判定: YOLO OR グリップ ===
            # どちらかがOKならペン持ってると判定
            pen_ok = pen_near_hand or grip_ok
            detect_method = ""
            if pen_near_hand:
                detect_method = "YOLO"
            elif grip_ok:
                detect_method = f"GRIP({best_grip_conf:.0%})"

            # ペンのバウンディングボックスを描画
            for (x1, y1, x2, y2, conf, cls_id) in pen_boxes:
                color = (0, 255, 0) if pen_near_hand else (0, 255, 255)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                label = f"ペン {conf:.0%}"
                draw_text_jp(frame, label, (int(x1), int(y1) - 8), 0.5, color, 2)

            # ==========================================
            # WAITING: ペンを手に持つのを待つ（叱らない）
            # ==========================================
            if phase == PHASE_WAITING:
                if pen_ok:
                    phase = PHASE_MONITORING
                    pen_held = True
                    last_pen_held_time = now
                    last_hand_seen_time = now
                    print(f"[検知] ペン検出（{detect_method}）！監視開始！")
                elif hand_detected_now:
                    draw_text_jp(frame, f"ペンを持ってください！ (グリップ: {best_grip_conf:.0%})",
                                 (w // 2 - 280, h // 2), 0.9, (182, 168, 83), 2)
                else:
                    draw_text_jp(frame, "手とペンをカメラに映してください...",
                                 (w // 2 - 280, h // 2), 0.9, (182, 168, 83), 2)

                # ヘッダー
                cv2.rectangle(frame, (0, 0), (w, 50), (0, 0, 0), -1)
                draw_text_jp(frame, "河野玄斗システム【鬼畜モード】", (10, 12), 0.6, (255, 255, 255))
                draw_text_jp(frame, "ペン待機中...", (10, 34), 0.5, (182, 168, 83), 1)

                cv2.imshow(WINDOW_NAME, frame)
                continue

            # ==========================================
            # MONITORING: ペン監視中
            # ==========================================
            if hand_detected_now:
                last_hand_seen_time = now

            if pen_ok:
                # ペン持ってる（YOLO or グリップ判定）= 勉強中OK
                pen_held = True
                last_pen_held_time = now
                if is_scolding:
                    sound.stop()
                    is_scolding = False
                    if video_cap:
                        video_cap.release()
                        video_cap = None
                    cv2.destroyWindow(VIDEO_WINDOW)
                    dur = now - scold_start_time
                    print(f"[復帰] ペン持った！（{detect_method}）勉強再開！（{dur:.1f}秒間叱られました）")
            else:
                # ペンなし
                pen_held = False

            # === 鬼畜モード: ペン持ってなければ発動 ===
            if not pen_held and pen_not_held_duration > idle_seconds:
                if not is_scolding:
                    is_scolding = True
                    scold_start_time = now
                    scold_count += 1
                    if force_max_vol:
                        set_max_system_volume()
                    sound.set_volume(volume)
                    sound.play(loops=-1)
                    # 河野玄斗動画も再生開始
                    video_cap = cv2.VideoCapture(VIDEO_PATH)
                    video_fps = video_cap.get(cv2.CAP_PROP_FPS) or 30
                    print(f"[発動 #{scold_count}] 何やってるんですか？勉強してください！！！")

            # === 統計 ===
            if pen_held:
                total_study_seconds += dt
            if is_scolding:
                total_scold_seconds += dt

            # === 描画 ===
            if is_scolding:
                scold_dur = now - scold_start_time
                flash = int(abs(math.sin(now * 5)) * 100)
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
                cv2.addWeighted(overlay, flash / 255.0, frame, 1 - flash / 255.0, 0, frame)
                draw_text_jp(frame, "何やってるんですか！勉強してください！！",
                             (w // 2 - 350, h // 2 - 30), 1.2, (255, 255, 255), 3)
                draw_text_jp(frame, f"{scold_dur:.0f}秒経過... 今すぐペンを持て！",
                             (w // 2 - 220, h // 2 + 20), 0.7, (255, 255, 255), 2)
                status_text = f"叱責中 ({scold_dur:.0f}秒) - ペンを持て！"
                status_color = (0, 0, 255)

                # === 河野玄斗動画を別ウィンドウで再生 ===
                if video_cap:
                    vret, vframe = video_cap.read()
                    if not vret:
                        # ループ: 最初に巻き戻す
                        video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        vret, vframe = video_cap.read()
                    if vret:
                        cv2.imshow(VIDEO_WINDOW, vframe)

            elif pen_held:
                status_text = f"ペン検出 [{detect_method}] - 勉強中... OK"
                status_color = (0, 200, 0)
            elif not hand_detected_now:
                time_gone = now - last_hand_seen_time
                remaining = max(0, hand_gone_grace - time_gone)
                draw_text_jp(frame, "！？手はどこですか！？",
                             (w // 2 - 200, h // 2), 0.9, (0, 0, 255), 2)
                progress = min(time_gone / hand_gone_grace, 1.0)
                bar_w = int(w * progress)
                cv2.rectangle(frame, (0, h - 10), (bar_w, h), (0, 0, 255), -1)
                status_text = f"手が消えた... 猶予 {remaining:.1f}秒"
                status_color = (107, 107, 255)
            else:
                # ペンが手にない
                remaining = max(0, idle_seconds - pen_not_held_duration)
                progress = min(pen_not_held_duration / idle_seconds, 1.0)
                bar_w = int(w * progress)
                cv2.rectangle(frame, (0, h - 10), (bar_w, h), (0, 140, 255), -1)
                if hand_detected_now:
                    draw_text_jp(frame, f"ペンがない！ (グリップ: {best_grip_conf:.0%})",
                                 (w // 2 - 220, h // 2), 0.9, (0, 140, 255), 2)
                else:
                    draw_text_jp(frame, "ペンはどこですか！？",
                                 (w // 2 - 180, h // 2), 0.9, (0, 140, 255), 2)
                status_text = f"ペンなし... {remaining:.1f}秒で発動"
                status_color = (67, 159, 255)

            # ヘッダー
            cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), -1)
            header_color = (0, 0, 255) if is_scolding else (255, 255, 255)
            draw_text_jp(frame, "河野玄斗システム【鬼畜モード】", (10, 20), 0.55, header_color)
            draw_text_jp(frame, status_text, (10, 45), 0.5, status_color, 2)

            # 統計
            elapsed = now - session_start_time if session_start_time > 0 else 0
            mins, secs = divmod(int(elapsed), 60)
            stats = (
                f"叱責: {scold_count}回 | "
                f"叱責時間: {total_scold_seconds:.0f}秒 | "
                f"勉強時間: {total_study_seconds:.0f}秒 | "
                f"経過: {mins}:{secs:02d}"
            )
            draw_text_jp(frame, stats, (10, 65), 0.4, (150, 150, 150))

            # 設定表示（右下）
            settings = (
                f"猶予:{idle_seconds:.1f}秒(1/2) "
                f"グリップ:{grip_threshold:.1f}(3/4) "
                f"消え猶予:{hand_gone_grace:.1f}秒(5/6) "
                f"YOLO+グリップ"
            )
            draw_text_jp(frame, settings, (w - 480, h - 15), 0.35, (100, 100, 100))

            cv2.imshow(WINDOW_NAME, frame)

    finally:
        sound.stop()
        if video_cap:
            video_cap.release()
        if cap:
            cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()
        if hands:
            hands.close()
        print()
        print(f"[終了] 合計 {scold_count} 回叱られました。勉強頑張ってください！")


if __name__ == "__main__":
    main()
