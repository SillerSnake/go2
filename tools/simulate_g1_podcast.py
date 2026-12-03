"""Проверка подкаста G1 без робота: «виртуальный G1» на этом компьютере.

Виртуальный робот рассылает звук своего «микрофона» по UDP multicast, как настоящий G1 (только через
адрес 127.0.0.1), а ответ принимает в «динамик» — поддельный AudioClient. Динамик слышен микрофону,
как у настоящего робота, поэтому заодно проверяется, что робот не отвечает сам себе.
Вопросы задаёт синтезатор голосом «ведущей». Ответы робота сохраняются в sim_output/, их можно послушать.

Запуск: venv/Scripts/python tools/simulate_g1_podcast.py
        venv/Scripts/python tools/simulate_g1_podcast.py --play     (ещё и проиграть ответы в колонках)
Без ключа ANTHROPIC_API_KEY вместо Claude отвечает заглушка: проверяется всё, кроме нейросети.
"""
import argparse
import os
import queue
import re
import socket
import sys
import threading
import time
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "examples"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import g1_podcast as p  # noqa: E402

QUESTIONS = [
    "Привет! Помаши нам рукой и представься, пожалуйста.",
    "Кто тебя создал и кто тебя программировал?",
    "Спасибо, что пришёл к нам на интервью!",
    "Расскажи подробнее, что ты умеешь и о чём мечтаешь.",
]
MUST_MENTION = {1: ("лабхаб", "муит")}       # номер вопроса (с 0) -> что обязательно должно прозвучать в ответе
HOST_VOICE = "ru_RU-irina-medium"            # голос «ведущей», чтобы не путать с роботом
OUT = os.path.join(ROOT, "sim_output")
PACKET = 320                                 # сэмплов в одном пакете микрофона (20 мс)
LED_NAMES = {(0, 255, 0): "зелёный", (0, 0, 255): "синий", (255, 255, 255): "белый"}


class VirtualG1:
    """Микрофон и динамик виртуального робота. Методы динамика повторяют AudioClient из unitree_sdk2py."""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton("127.0.0.1"))
        self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
        self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
        self.direct = None                   # очередь, если multicast через 127.0.0.1 не работает
        self.lock = threading.Lock()
        self.voice = np.zeros(0, dtype=np.int16)     # что сейчас говорит ведущая
        self.speaker = np.zeros(0, dtype=np.int16)   # что сейчас играет динамик робота
        self.calls = []                      # (время, stream_id, звук) для каждого PlayStream
        self.leds, self.stops = [], 0
        threading.Thread(target=self._mic, daemon=True).start()

    def say(self, pcm):
        with self.lock:
            self.voice = np.concatenate([self.voice, np.frombuffer(pcm, dtype=np.int16)])

    def _mic(self):
        rng = np.random.default_rng(0)
        next_t = time.perf_counter()
        while True:
            with self.lock:
                v, self.voice = self.voice[:PACKET], self.voice[PACKET:]
                s, self.speaker = self.speaker[:PACKET], self.speaker[PACKET:]
            frame = rng.normal(0, 60, PACKET)                    # шум комнаты
            frame[: len(v)] += v
            frame[: len(s)] += 0.6 * s                           # микрофон слышит динамик робота
            data = np.clip(frame, -32768, 32767).astype(np.int16)
            if self.direct is not None:
                self.direct.put(data)
            else:
                self.sock.sendto(data.tobytes(), (p.MIC_GROUP, p.MIC_PORT))
            next_t += PACKET / p.RATE
            time.sleep(max(0.0, next_t - time.perf_counter()))

    def PlayStream(self, app_name, stream_id, pcm_data):
        self.calls.append((time.time(), stream_id, bytes(pcm_data)))
        with self.lock:
            self.speaker = np.concatenate([self.speaker, np.frombuffer(pcm_data, dtype=np.int16)])
        return 0, None

    def PlayStop(self, app_name):
        self.stops += 1
        return 0

    def LedControl(self, r, g, b):
        self.leds.append(LED_NAMES.get((r, g, b), str((r, g, b))))
        return 0


class VirtualBody:
    """Суставы виртуального G1 в стойке — значения сняты с настоящего робота. Записывает каждую команду жестов, как их
    получил бы робот (LowCmd с контрольной суммой собирается по-настоящему, чтобы честно мерить время)."""
    REST = np.zeros(29)
    REST[p.WAIST] = [-0.02, 0.01, -0.04]
    REST[p.LEFT_ARM] = [0.10, 0.03, 0.01, 1.49, -0.14, 0.05, 0.18]
    REST[p.RIGHT_ARM] = [0.11, -0.02, -0.13, 1.27, 0.03, 0.23, -0.30]
    HAND_REST = {"left": np.array([-0.05, 0.94, 1.54, -1.34, -1.81, -1.63, -1.80]),       # кулак
                 "right": np.array([-0.03, -0.97, -1.66, 1.56, 1.72, 1.56, 1.72])}

    def __init__(self):
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        self.cmd, self.crc = unitree_hg_msg_dds__LowCmd_(), CRC()
        self.crc._crc_py = p.fast_crc
        self.arm_log, self.hand_log = [], {"left": [], "right": []}

    def arm_state(self):
        return self.REST.copy()

    def hand_state(self, side):
        return self.HAND_REST[side].copy()

    def send_arm(self, q, weight):
        for j in p.WAIST + p.LEFT_ARM + p.RIGHT_ARM:
            self.cmd.motor_cmd[j].q = float(q[j])
        self.cmd.motor_cmd[p.ARM_SDK_WEIGHT].q = float(weight)
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.arm_log.append((time.time(), np.array(q, dtype=float), float(weight)))

    def send_hand(self, side, q, release=False):
        self.hand_log[side].append((time.time(), None if release else np.array(q, dtype=float), release))


class FakeArmActions:
    """Вместо G1ArmActionClient: записывает команды встроенных жестов, как их получил бы робот."""

    def __init__(self):
        self.calls = []

    def ExecuteAction(self, action_id):
        self.calls.append((time.time(), action_id))
        return 0


class RecordingBuiltin(p.BuiltinGestures):
    def __init__(self, client):
        super().__init__(client)
        self.log = []

    def say(self, tags, pcm, start):
        added = super().say(tags, pcm, start)
        self.log.append((start, pcm, added))
        return added


def check_builtin(gestures, client):
    """Проверки встроенных жестов: держащие отпускаются, жесты не накладываются, авария отпускает руки сразу."""
    holds = {a: h for a, h in p.BUILTIN_ACTIONS.values()}
    calls = client.calls
    released_ok, overlap, pending = True, False, None    # pending = (время, действие) жеста, который ещё идёт
    for t, a in calls:
        if a == p.RELEASE_ARM:
            pending = None
            continue
        if pending is not None:
            pt, pa = pending
            if holds[pa] or t - pt < p.BUILTIN_DONE:      # держащий не отпущен / самозавершающийся не закончился
                overlap = True
        pending = (t, a)
    if pending is not None and holds[pending[1]]:
        released_ok = False
    done = [tag for _, tag in gestures.done]
    lines = " → ".join(done) or "не было"
    skipped = ", ".join(gestures.skipped) or "нет"
    counts = {t: gestures.history.count(t) for t in dict.fromkeys(gestures.history)}
    repeats = sum(a == b and a != "привет" for a, b in zip(gestures.history, gestures.history[1:]))
    # аварийная остановка посреди «держащего» жеста
    test = FakeArmActions()
    g = p.BuiltinGestures(test)
    g.start()
    g.say([("ура", 0.0)], b"\0\0" * p.RATE, time.time())
    time.sleep(0.6)
    t0 = time.time()
    g.stop(emergency=True)
    released = [t for t, a in test.calls if a == p.RELEASE_ARM]
    fast = bool(released) and released[0] - t0 < 0.2
    yes = lambda c: "да" if c else "НЕТ — ПРОБЛЕМА"
    return {
        "жесты, которые выполнил робот": lines,
        "пропущены (опоздали к своей фразе)": skipped,
        "сколько раз каждый жест": ", ".join(f"{t} {n}" for t, n in counts.items()),
        "один жест два раза подряд": yes(repeats == 0).replace("да", "нет").replace("НЕТ — ПРОБЛЕМА", f"{repeats} раз — ПРОБЛЕМА"),
        "держащие жесты отпускаются": yes(released_ok),
        "следующий жест — только после окончания предыдущего": yes(not overlap),
        "Ctrl+C посреди жеста сразу отпускает руки": yes(fast) + (f" (через {(released[0] - t0) * 1000:.0f} мс)" if fast else ""),
    }


class RecordingGestures(p.Gestures):
    """Жесты, которые ещё и запоминают фразы (когда, что прозвучало, какой жест) — для видео-превью."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log = []

    def say(self, tags, pcm, start):
        added = super().say(tags, pcm, start)
        self.log.append((start, pcm, added))
        return added


def check_crc():
    """fast_crc должен считать ровно то же, что медленная функция из SDK."""
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.utils.crc import CRC
    sdk = CRC()
    rng = np.random.default_rng(1)
    for _ in range(5):
        cmd = unitree_hg_msg_dds__LowCmd_()
        for m in cmd.motor_cmd:
            m.q, m.kp, m.kd = (float(x) for x in rng.normal(0, 1, 3))
        words = sdk._CRC__Trans(sdk._CRC__PackHGLowCmd(cmd))
        if sdk._crc_py(words) != p.fast_crc(words):
            return False
    return True


def check_gestures(body):
    """Проверки безопасности жестов по записанным командам."""
    log = body.arm_log
    if not log:
        return {"жесты": "команд не было — ПРОБЛЕМА"}
    times = np.array([x[0] for x in log])
    qs = np.array([x[1] for x in log])
    ws = np.array([x[2] for x in log])
    arm = p.LEFT_ARM + p.RIGHT_ARM
    lo = np.concatenate([p.LEFT_ARM_LIMITS[:, 0], p.RIGHT_ARM_LIMITS[:, 0]])
    hi = np.concatenate([p.LEFT_ARM_LIMITS[:, 1], p.RIGHT_ARM_LIMITS[:, 1]])
    step = np.abs(np.diff(qs[:, arm], axis=0)).max() if len(qs) > 1 else 0
    dw = np.abs(np.diff(ws)).max() if len(ws) > 1 else 0
    grab = ws < 1.0 - 1e-9
    start_jump = np.abs(qs[0] - body.REST).max()
    end_err = np.abs(qs[-1] - body.REST).max()
    # пока робот не отдал руки полностью (вес < 1) в начале, поза должна совпадать с исходной
    first_full = int(np.argmax(ws >= 1.0)) if (ws >= 1.0).any() else len(ws)
    grab_moves = np.abs(qs[:first_full] - body.REST).max() if first_full else 0.0
    dev = np.abs(qs[:, arm] - body.REST[arm]).max(axis=0)
    hits = sum(p.arms_collide(q[p.LEFT_ARM], q[p.RIGHT_ARM] * p.MIRROR) for q in qs[::5])
    names = ["плечо вперёд", "плечо в сторону", "плечо поворот", "локоть", "запястье"]
    span = ", ".join(f"{n} {np.degrees(max(dev[i], dev[i + 7])):.0f}°" for i, n in enumerate(names))
    gaps = np.diff(times) * 1000
    gaps = gaps[gaps < 1000]                 # паузы между ответами (руки отданы роботу) не считаем
    hands = {}
    for side, hl in body.hand_log.items():
        qh = np.array([x[1] for x in hl if x[1] is not None])
        # исходная поза настоящей кисти бывает чуть за пределами из примера Unitree — её и считаем допустимой границей
        lo_h = np.minimum(p.HAND_LIMITS[side][:, 0], body.HAND_REST[side]) - 1e-6
        hi_h = np.maximum(p.HAND_LIMITS[side][:, 1], body.HAND_REST[side]) + 1e-6
        inside = len(qh) == 0 or ((qh >= lo_h) & (qh <= hi_h)).all()
        hands[side] = f"{len(qh)} команд, в пределах: {'да' if inside else 'НЕТ'}, отпущена в конце: " \
                      f"{'да' if hl and hl[-1][2] else 'НЕТ'}"
    ok = lambda c: "да" if c else "НЕТ — ПРОБЛЕМА"
    return {
        "команд рукам": f"{len(log)}, период {np.median(gaps):.0f} мс (нужно 20), "
                        f"самая длинная пауза внутри ответа {gaps.max():.0f} мс",
        "суставы в пределах URDF": ok(((qs[:, arm] >= lo) & (qs[:, arm] <= hi)).all()),
        "скорость суставов": f"до {step / p.Gestures.DT:.2f} рад/с (потолок {p.MAX_SPEED}) — {ok(step <= p.MAX_SPEED * p.Gestures.DT + 1e-9)}",
        "вес управления меняется плавно": ok(dw <= p.Gestures.DT / 0.3 + 1e-9),
        "без рывка при захвате рук": ok(start_jump < 1e-9 and grab_moves < 1e-9),
        "руки не задевают корпус, голову и друг друга": ok(hits == 0) + ("" if hits == 0 else f" ({hits} кадров)"),
        "талия неподвижна": ok(np.abs(qs[:, p.WAIST] - body.REST[p.WAIST]).max() < 1e-9),
        "в конце руки в исходной позе и отданы роботу": ok(end_err < 0.02 and ws[-1] == 0.0),
        "размах жестов": span,
        "локти не дальше комфортного предела": f"максимум {qs[:, [p.LEFT_ARM[3], p.RIGHT_ARM[3]]].max():.2f} рад "
                                               f"(предел {p.ELBOW_COMFORT}, упор 2.09) — "
                                               f"{ok(qs[:, [p.LEFT_ARM[3], p.RIGHT_ARM[3]]].max() <= p.ELBOW_COMFORT + 1e-9)}",
        "кисть левая": hands["left"],
        "кисть правая": hands["right"],
    }


class DirectMic:
    def __init__(self, q):
        self.q = q

    def read(self):
        return self.q.get()


class StubBrain:
    """Заглушка вместо Claude, когда ключа нет."""

    def ask(self, question, on_sentence):
        on_sentence("Это проверочный ответ без нейросети.")
        on_sentence(f"Я услышал вопрос: {question}")


class Recorder:
    def __init__(self, brain):
        self.brain, self.sentences = brain, []

    def ask(self, question, on_sentence):
        def keep(s):
            self.sentences.append(s.strip())
            on_sentence(s)
        self.brain.ask(question, keep)


def connect_mic(robot):
    """Слушаем виртуального робота тем же классом, что и настоящего."""
    try:
        mic = p.RobotMic("127.0.0.1")
        mic.read()
        return mic, "UDP multicast 239.168.123.161:5555 (как у настоящего G1)"
    except (OSError, RuntimeError) as e:
        robot.direct = queue.Queue()
        return DirectMic(robot.direct), f"напрямую (multicast через 127.0.0.1 не заработал: {e})"


def loud_frames(listener, seconds):
    """Сколько кадров за seconds секунд громче порога — так видно, слышит ли робот сам себя."""
    loud, n = 0, 0
    threshold = max(listener.noise * listener.sensitivity, 300.0)
    for frame in listener.frames():
        n += 1
        loud += p.rms(frame) > threshold
        if n * p.FRAME >= seconds * p.RATE:
            return loud


def words(text):
    return set(re.findall(r"\w+", text.lower()))


def save_wav(path, pcm):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(p.RATE)
        w.writeframes(pcm)


def main(args):
    os.makedirs(OUT, exist_ok=True)
    robot = VirtualG1()
    mic, how = connect_mic(robot)
    print("Микрофон робота:", how)

    speaker = p.RobotSpeaker.__new__(p.RobotSpeaker)     # без DDS: вместо AudioClient — виртуальный робот
    speaker.client = robot
    host, robot_voice = p.Voice(HOST_VOICE, "+0%"), p.Voice(args.voice, "+0%")
    if p.api_key():
        mode = None if args.no_gestures else "arm" if args.arm_gestures else "builtin"
        brain, brain_name = Recorder(p.Brain(mode)), f"Claude ({p.MODEL})"
    else:
        brain, brain_name = Recorder(StubBrain()), "ЗАГЛУШКА (ключ ANTHROPIC_API_KEY не найден)"
    print("Нейросеть:", brain_name)
    body = VirtualBody()
    arm_actions = FakeArmActions()
    if args.no_gestures:
        gestures = p.NoGestures()
    elif args.arm_gestures:
        gestures = RecordingGestures(body, args.gesture_scale)
    else:
        gestures = RecordingBuiltin(arm_actions)
    transcribe = p.Transcriber(args.whisper)

    listener = p.Listener(mic, silence_sec=1.0, sensitivity=3.0)
    listener.calibrate()
    report, wavs = [], []
    for i, question in enumerate(QUESTIONS, 1):
        print(f"\n=== Вопрос {i} ===")
        pcm = host(question)
        robot.leds.clear()
        brain.sentences.clear()
        calls_before = len(robot.calls)
        speaker.led(0, 255, 0)
        robot.say(pcm)
        question_end = time.time() + len(pcm) / (2 * p.RATE)
        audio = listener.next_phrase()
        speaker.led(0, 0, 255)
        heard = transcribe(audio)
        print("Распознано:", heard)
        listener.mute()
        try:
            p.answer(heard, brain, robot_voice, speaker, gestures)
        finally:
            listener.unmute()
        echo = loud_frames(listener, 3.0)

        calls = robot.calls[calls_before:]
        answer_pcm = b"".join(c[2] for c in calls)
        sizes = [len(c[2]) for c in calls]
        common = words(question) & words(heard)
        said = " ".join(p.split_gesture(s)[1] for s in brain.sentences)
        tags = [" + ".join(t for t, _ in p.split_gesture(s)[0]) or "—" for s in brain.sentences]
        item = {
            "вопрос": question,
            "распознано": heard,
            "точность распознавания": f"{100 * len(common) / max(1, len(words(question))):.0f}% слов",
            "ответ": said,
            "жесты по фразам": " → ".join(tags),
        }
        if i - 1 in MUST_MENTION:
            missing = [w for w in MUST_MENTION[i - 1] if w not in said.lower()]
            item["упомянул создателей"] = "да" if not missing else f"НЕТ, не прозвучало: {', '.join(missing)}"
        report.append(item)
        report[-1].update({
            "робот начал говорить через": f"{calls[0][0] - question_end:.1f} с после конца вопроса" if calls else "—",
            "длина ответа": f"{len(answer_pcm) / (2 * p.RATE):.1f} с звука, {len(calls)} кусков, "
                            f"самый большой {max(sizes, default=0)} байт (предел 96000)",
            "один stream_id на ответ": len({c[1] for c in calls}) == 1,
            "лампа": " → ".join(robot.leds),
            "робот слышал сам себя после ответа": "да, ПРОБЛЕМА" if echo > 3 else "нет",
        })
        path = os.path.join(OUT, f"answer_{i}.wav")
        save_wav(path, answer_pcm)
        wavs.append(path)

    print("\n================ ИТОГ СИМУЛЯЦИИ ================")
    print("Нейросеть:", brain_name)
    for i, r in enumerate(report, 1):
        print(f"\nВопрос {i}:")
        for k, v in r.items():
            print(f"  {k}: {v}")
    if not args.no_gestures and not args.arm_gestures:
        print("\nВстроенные жесты Unitree (все ответы):")
        for k, v in check_builtin(gestures, arm_actions).items():
            print(f"  {k}: {v}")
    if args.arm_gestures:
        print("\nЖесты (все ответы):")
        print("  контрольная сумма команд совпадает с SDK:", "да" if check_crc() else "НЕТ — ПРОБЛЕМА")
        for k, v in check_gestures(body).items():
            print(f"  {k}: {v}")
        if body.arm_log:
            import gesture_preview
            video = os.path.join(OUT, "interview_preview.mp4")
            gesture_preview.render(body.arm_log, gestures.log, video)
            print("  видео-превью (жесты + голос):", video)
    print("\nОтветы робота сохранены:", ", ".join(wavs))
    if args.play:
        import sounddevice as sd
        for path in wavs:
            with wave.open(path) as w:
                sd.play(np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16), p.RATE, blocking=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Проверка подкаста на виртуальном G1")
    ap.add_argument("--whisper", default="small", help="модель Whisper, как в g1_podcast.py")
    ap.add_argument("--voice", default=p.DEFAULT_PIPER, help="голос робота, как в g1_podcast.py")
    ap.add_argument("--play", action="store_true", help="проиграть ответы робота в колонках")
    ap.add_argument("--gesture-scale", type=float, default=1.0, help="размах жестов, как в g1_podcast.py")
    ap.add_argument("--no-gestures", action="store_true", help="не проверять жесты")
    ap.add_argument("--arm-gestures", action="store_true", help="проверять экспериментальные жесты rt/arm_sdk")
    main(ap.parse_args())
