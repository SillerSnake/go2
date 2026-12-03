"""Видео-превью жестов G1: «скелет» робота спереди и сбоку двигается по тем же командам, что получил бы робот,
и говорит синхронно с ними. Робот не нужен.

Запуск: venv/Scripts/python tools/gesture_preview.py           (готовый сценарий из нескольких фраз)
Результат: sim_output/gestures_preview.mp4
Ещё превью сохраняет tools/simulate_g1_podcast.py — по ответам настоящего Claude.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "examples"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import g1_podcast as p  # noqa: E402

# Сценарий: фразы с метками жестов, как их пишет нейросеть
DEMO = [
    "[привет] Привет всем!",
    "[я] Я робот Джи один, и [открыто] я очень рад [вам] быть у вас в гостях.",
    "[объясняю] Тело мне сделала компания Юнитри, а [акцент] разговаривать научили в ЛабХабе МУИТ.",
    "[думаю] Чего я хочу? [вверх] Наверное, однажды провести интервью [широко] со всем миром.",
    "[чуть] Пока у меня есть небольшие трудности, [нет] но сдаваться я не собираюсь!",
    "[сомнение] Умею ли я танцевать? Сложно сказать. [ура] Но попробовать готов!",
    "[привет] Спасибо, до встречи!",
]
TAG_EN = {"привет": "hello (wave)", "открыто": "open arms", "объясняю": "explaining", "акцент": "emphasis",
          "сомнение": "doubt / shrug", "спокойно": "calm", "вам": "to you", "я": "me (hand to chest)",
          "широко": "wide / big", "чуть": "small / a bit", "вверх": "up / future", "ура": "hooray (both up)",
          "думаю": "thinking", "нет": "no (sweep)"}

W, H, FPS = 960, 540, 25
SCALE = 330                              # пикселей на метр
arm_points = p.arm_points


def draw_robot(img, q, view, cx):
    """view='front' — лицом к зрителю (левая рука робота справа на экране), 'side' — вид справа."""
    def to_px(pt):
        horizontal = pt[1] if view == "front" else pt[0]
        return int(cx + horizontal * SCALE), int(H - 40 - pt[2] * SCALE)

    grey, dark = (170, 170, 170), (90, 90, 90)
    hip_w = 0.10 if view == "front" else 0.0
    torso_w = 0.15 if view == "front" else 0.06
    for sign in (-1, 1):                                       # ноги
        cv2.line(img, to_px([0, sign * hip_w, 0.62]), to_px([0, sign * hip_w, 0.0]), grey, 10)
    cv2.rectangle(img, to_px([-torso_w, -torso_w, 1.08]), to_px([torso_w, torso_w, 0.62]), grey, -1)
    cv2.circle(img, to_px([0, 0, 1.22]), int(0.09 * SCALE), grey, -1)
    cv2.line(img, (cx - 200, H - 40), (cx + 200, H - 40), dark, 2)
    arms = [(arm_points(q[p.LEFT_ARM], False), (60, 170, 255)), (arm_points(q[p.RIGHT_ARM] * p.MIRROR, True), (80, 220, 120))]
    if view == "side":                                         # дальняя рука — первой, чтобы ближняя была поверх
        arms = arms[::-1]
    for pts, color in arms:
        px = [to_px(pt) for pt in pts]
        cv2.line(img, px[0], px[1], color, 9)
        cv2.line(img, px[1], px[2], color, 7)
        cv2.circle(img, px[2], 9, color, -1)
        cv2.circle(img, px[1], 6, (40, 40, 40), -1)


def segments(times, gap=0.5):
    """Куски времени, когда руками управляли (между ответами — пропускаем)."""
    out, start = [], times[0]
    for a, b in zip(times[:-1], times[1:]):
        if b - a > gap:
            out.append((start, a))
            start = b
    out.append((start, times[-1]))
    return out


def render(arm_log, phrases, path):
    """arm_log: [(time, q29, weight)], phrases: [(start, pcm, [(начало жеста, жест), ...])] — всё в time.time()."""
    import av
    times = np.array([x[0] for x in arm_log])
    qs = np.array([x[1] for x in arm_log])
    segs = segments(times)
    total = sum(b - a for a, b in segs) + 0.5 * (len(segs) - 1)
    audio = np.zeros(int((total + 1.0) * p.RATE), dtype=np.float32)
    frames, offset = [], 0.0
    marks = sorted((g_start, tag, start + len(pcm) / (2 * p.RATE)) for start, pcm, entries in phrases
                   for g_start, tag in entries)
    for a, b in segs:
        for start, pcm, _ in phrases:
            if a - 0.5 <= start <= b:
                i = int((start - a + offset) * p.RATE)
                x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
                x = x[: max(0, len(audio) - i)]
                audio[i:i + len(x)] += x
        for t in np.arange(a, b, 1 / FPS):
            frames.append((t, offset + t - a))
        offset += b - a + 0.5
    container = av.open(path, "w")
    vs = container.add_stream("libx264", rate=FPS)
    vs.width, vs.height, vs.pix_fmt = W, H, "yuv420p"
    aus = container.add_stream("aac", rate=p.RATE)
    aus.layout = "mono"
    for t, vt in frames:
        k = max(0, np.searchsorted(times, t, side="right") - 1)
        img = np.full((H, W, 3), 255, np.uint8)
        draw_robot(img, qs[k], "front", W // 4)
        draw_robot(img, qs[k], "side", 3 * W // 4)
        now = [m for m in marks if m[0] <= t]
        tag = TAG_EN.get(now[-1][1], "") if now and t < max(now[-1][2], now[-1][0] + p.MIN_HOLD) + 0.3 else ""
        cv2.putText(img, "front", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(img, "side (robot faces right)", (W // 2 + 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(img, f"gesture: {tag}", (20, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 180), 2)
        cv2.putText(img, f"{vt:5.1f} s", (W - 120, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        frame = av.VideoFrame.from_ndarray(img, format="bgr24")
        for packet in vs.encode(frame):
            container.mux(packet)
    for packet in vs.encode():
        container.mux(packet)
    n = aus.codec_context.frame_size or 1024
    for i in range(0, len(audio) - n, n):
        frame = av.AudioFrame.from_ndarray(audio[i:i + n].reshape(1, -1), format="fltp", layout="mono")
        frame.sample_rate, frame.pts = p.RATE, i
        for packet in aus.encode(frame):
            container.mux(packet)
    for packet in aus.encode():
        container.mux(packet)
    container.close()
    return total


def demo(scale):
    import simulate_g1_podcast as sim
    body = sim.VirtualBody()
    gestures = sim.RecordingGestures(body, scale)
    voice = p.Voice(p.DEFAULT_PIPER, "+0%")
    gestures.start()
    t = time.time() + 0.5
    for line in DEMO:
        tags, text = p.split_gesture(line)
        pcm = voice(text)
        gestures.say(tags, pcm, t)
        t += len(pcm) / (2 * p.RATE) + 0.3
    time.sleep(max(0.0, t - time.time()) + 0.3)
    gestures.stop()
    return body, gestures


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Видео-превью жестов G1")
    ap.add_argument("--gesture-scale", type=float, default=1.0)
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "sim_output"), exist_ok=True)
    body, gestures = demo(args.gesture_scale)
    path = os.path.join(ROOT, "sim_output", "gestures_preview.mp4")
    seconds = render(body.arm_log, gestures.log, path)
    import simulate_g1_podcast as sim
    for k, v in sim.check_gestures(body).items():
        print(f"  {k}: {v}")
    print(f"Видео: {path} ({seconds:.0f} с)")
