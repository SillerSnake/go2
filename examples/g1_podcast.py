"""Робот G1 ведёт подкаст: слушает вопрос, переводит речь в текст, отправляет его нейросети Claude
и отвечает голосом через динамик робота.

Цепочка: микрофон -> Whisper (речь в текст, на этом компьютере) -> Claude (ответ) -> Piper (голос, тоже здесь) -> динамик.

Подготовка (один раз):
    venv/Scripts/python -m pip install -r requirements-podcast.txt
    setx ANTHROPIC_API_KEY "ваш-ключ"          (потом открыть новый терминал)
    В приложении Unitree: Device -> Data -> Voice Assistant -> Wake-up Conversation Mode
    (без этого робот не отдаёт звук своего микрофона в сеть).

Запуск:
    venv/Scripts/python examples/g1_podcast.py                       (микрофон и динамик робота)
    venv/Scripts/python examples/g1_podcast.py --mic local           (микрофон ноутбука, динамик робота)
    venv/Scripts/python examples/g1_podcast.py --mic local --speaker local   (без робота, всё на ноутбуке)
    venv/Scripts/python examples/g1_podcast.py --text --speaker local       (вопросы с клавиатуры)
    venv/Scripts/python examples/g1_podcast.py --gestures            (ещё и встроенные жесты Unitree по смыслу)
Остановка: Ctrl+C (сразу обрывает звук и отпускает руки).
"""
import argparse
import asyncio
import math
import os
import queue
import random
import re
import socket
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDORED_DDS = os.path.join(ROOT, "vendor", "cyclonedds")
if sys.platform == "win32" and os.path.isdir(VENDORED_DDS) and "CYCLONEDDS_HOME" not in os.environ:
    os.environ["CYCLONEDDS_HOME"] = VENDORED_DDS

RATE = 16000                       # и микрофон G1, и его динамик работают с 16 кГц, 16 бит, моно
FRAME = 480                        # 30 мс
MIC_GROUP, MIC_PORT = "239.168.123.161", 5555
MODEL = "claude-opus-5-5"
PIPER_DIR = os.path.join(ROOT, "models", "piper")
DEFAULT_PIPER = "ru_RU-dmitri-medium"

PERSONA_FILE = os.path.join(ROOT, "examples", "g1_persona.txt")

SYSTEM_PROMPT = """Ты — человекоподобный робот Unitree G1, гость интервью. Тебе задают вопросы вслух, \
твой ответ сразу озвучивается синтезатором речи.

Как отвечать:
- По-русски, живым разговорным языком, как в интервью.
- Коротко: одно-два предложения, примерно до 30 слов. Сразу по сути, без вступлений вроде «отличный вопрос», \
без пересказа вопроса и без встречных вопросов в конце. Подробнее — только если прямо попросят.
- Только текст для произнесения: без списков, заголовков, markdown, эмодзи, ссылок и кода.
- Числа, единицы, сокращения и иностранные названия пиши так, как их произносят по-русски.
- Вопрос приходит из распознавания речи и может быть с ошибками. Если смысл понятен — отвечай; \
если нет — коротко переспроси.
- Можно шутить и иметь своё мнение, но о себе говори только то, что есть в фактах ниже или что ты точно знаешь; \
не выдумывай людей, даты и возможности."""

# Встроенные жесты Unitree: их выполняет контроллер робота, каждый длится 3–5 секунд
BUILTIN_PROMPT = """

Жесты: ты жестикулируешь, когда говоришь, как живой человек. Ставь метку жеста в квадратных скобках в начале \
КАЖДОГО предложения — робот делает жест, пока произносит это предложение. Метки не произносятся. \
Жесты должны быть разнообразными, как у живого человека: чередуй [вам], [открыто] и [вверх], не повторяй один жест \
подряд и не делай один жест больше одного раза за ответ. [сердце] — только для благодарности и искренних чувств, \
не на каждое «я». Яркие жесты ([ура], [хлопок], [любовь], [пять]) — только когда по смыслу есть радость или восторг; \
[привет] — только для приветствия, прощания и «помаши». Жесты:
[вам] — протянуть руку к собеседнику: обращение, объяснение, «смотрите», «вы», «вот как это устроено»;
[открыто] — раскрыть руки: рассказ о себе, радушие, «всё просто», «вот такой я»;
[вверх] — правая рука вверх: важная мысль, цель, будущее, «главное — …»;
[сердце] — правая рука на сердце: «спасибо», «искренне», «от всей души», «мне очень приятно»;
[нет] — жест отказа: «нет», «не согласен», «ни в коем случае»;
[привет] — помахать рукой над головой: приветствие, прощание, «помаши»;
[ура] — обе руки вверх: радость, восторг, победа;
[хлопок] — хлопнуть в ладоши: «браво», «отлично», «здорово»;
[любовь] — сердечко руками: «люблю», «обожаю»;
[пять] — дать пять: «дай пять», «отличная работа».
Пример: «[привет] Привет всем! [открыто] Я робот Джи один. [вам] Задавайте вопросы, отвечу на любые.»"""

# Экспериментальные низкоуровневые жесты (rt/arm_sdk) — только с --arm-gestures
ARM_PROMPT = """

Жесты: ты говоришь руками, как живой человек. Ставь метки жестов в квадратных скобках прямо перед словами, \
к которым жест относится: одна метка в начале каждого предложения и, если предложение длинное, ещё одна в середине — \
не больше двух на предложение, иначе руки не успевают. Робот сделает жест в тот момент, когда произносит эти слова. \
Метки не произносятся. Если просят помахать или поприветствовать — обязательно [привет]. Жесты:
[привет] — помахать рукой: приветствие и прощание;
[открыто] — раскрыть руки: радушие, рассказ о себе, «всё просто»;
[объясняю] — объяснять одной рукой: как устроено, факты, примеры;
[акцент] — собранные кисти, удар: главное, уверенное утверждение;
[сомнение] — развести руками: «не знаю», «сложно сказать», недоумение;
[вам] — рука к собеседнику, ладонь вверх: «вы», «вам», гости, «спасибо за вопрос»;
[я] — рука к своей груди: «я», «меня», «мой»;
[широко] — руки широко: «большой», «много», «весь мир», «все»;
[чуть] — кисти близко: «немного», «маленький», «точно», детали;
[вверх] — рука вверх: будущее, рост, «лучший», цель;
[ура] — обе руки вверх: радость, восторг, победа;
[думаю] — рука у груди, раздумье: «хороший вопрос», «дайте подумать», «наверное»;
[нет] — рука качается из стороны в сторону: отрицание, «нет», «ни в коем случае»;
[спокойно] — нейтрально, просто говорю.
Пример: «[привет] Привет! [я] Я робот Джи один, и [открыто] я очень рад [вам] всем здесь.»"""

GESTURE_NAMES = ("привет", "открыто", "объясняю", "акцент", "сомнение", "вам", "я", "широко", "чуть", "вверх",
                 "ура", "думаю", "нет", "спокойно", "сердце", "рукопожатие", "хлопок", "любовь", "пять")
GESTURE_TAG = re.compile(r"\[\s*(" + "|".join(GESTURE_NAMES) + r")\s*\]", re.I)


def load_persona(gestures=None):
    """Подсказка для Claude: правила + жесты ("builtin", "arm" или None) + факты о себе из g1_persona.txt."""
    prompt = SYSTEM_PROMPT + {"builtin": BUILTIN_PROMPT, "arm": ARM_PROMPT}.get(gestures, "")
    try:
        with open(PERSONA_FILE, encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]
    except OSError:
        return prompt
    return prompt + "\n\nФакты о тебе:\n" + "\n".join(lines)


def split_gesture(sentence):
    """«[я] Меня научили [акцент] в ЛабХабе» -> ([("я", 0.0), ("акцент", 0.6)], "Меня научили в ЛабХабе").
    Число — где в тексте стоит метка (доля длины), по нему жест совпадает по времени со словом.
    Метки вырезаются из речи; неизвестные [слова] в скобках тоже, чтобы робот их не прочитал."""
    tags, pieces, length = [], [], 0
    for part in re.split(r"(\[[^\]]{1,20}\])", sentence):
        found = GESTURE_TAG.fullmatch(part.strip())
        if found:
            tags.append((found.group(1).lower(), length))
        elif not re.fullmatch(r"\[[^\]]{1,20}\]", part.strip()):
            pieces.append(part)
            length += len(part)
    text = re.sub(r"\s{2,}", " ", "".join(pieces)).strip()
    return [(tag, pos / max(1, length)) for tag, pos in tags], text

# Whisper на тишине и шуме иногда «слышит» такие фразы из субтитров
HALLUCINATIONS = ("продолжение следует", "субтитры", "редактор субтитров", "спасибо за просмотр",
                  "подписывайтесь на канал", "dimatorzok", "спокойная музыка", "музыкальная заставка",
                  "динамичная музыка", "веселая музыка", "весёлая музыка", "грустная музыка", "аплодисменты",
                  "смех в зале")


# ---------------- Микрофон ----------------

class RobotMic:
    """Звук микрофона G1: робот рассылает его по UDP multicast (16 кГц, 16 бит, моно)."""

    def __init__(self, local_ip):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("", MIC_PORT))
        mreq = socket.inet_aton(MIC_GROUP) + socket.inet_aton(local_ip)
        self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        self.sock.settimeout(3.0)

    def read(self):
        try:
            data, _ = self.sock.recvfrom(65536)
        except socket.timeout:
            raise RuntimeError(
                "От микрофона робота нет звука. Включите в приложении Unitree режим "
                "Wake-up Conversation Mode (Device -> Data -> Voice Assistant) и проверьте --ip.")
        return np.frombuffer(data[: len(data) // 2 * 2], dtype=np.int16)


class LocalMic:
    """Микрофон этого компьютера."""

    def __init__(self):
        import sounddevice as sd
        self.q = queue.Queue()
        self.stream = sd.InputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=FRAME,
                                     callback=lambda data, *_: self.q.put(data[:, 0].copy()))
        self.stream.start()

    def read(self):
        return qget(self.q)


class Listener:
    """Режет поток с микрофона на фразы: начало — когда громкость выше фона, конец — после паузы."""

    def __init__(self, mic, silence_sec, sensitivity):
        self.mic = mic
        self.silence_frames = int(silence_sec * RATE / FRAME)
        self.sensitivity = sensitivity
        self.muted = threading.Event()        # пока робот говорит, себя не слушаем
        self.q = queue.Queue()
        self.error = None
        self.buf = np.zeros(0, dtype=np.int16)
        self.noise = None
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        """Микрофон читается всегда, иначе звук копится в буфере и потом попадает в следующий вопрос."""
        try:
            while True:
                chunk = self.mic.read()
                if not self.muted.is_set():
                    self.q.put(chunk)
        except Exception as e:
            self.error = e
            self.q.put(None)

    def mute(self):
        self.muted.set()

    def unmute(self):
        while not self.q.empty():
            self.q.get_nowait()
        self.buf = np.zeros(0, dtype=np.int16)
        self.muted.clear()

    def frames(self):
        while True:
            chunk = qget(self.q)
            if chunk is None:
                raise self.error
            self.buf = np.concatenate([self.buf, chunk])
            while len(self.buf) >= FRAME:
                frame, self.buf = self.buf[:FRAME], self.buf[FRAME:]
                yield frame

    def calibrate(self, seconds=1.0):
        levels = []
        for frame in self.frames():
            levels.append(rms(frame))
            if len(levels) * FRAME >= seconds * RATE:
                break
        self.noise = max(float(np.median(levels)), 50.0)

    def next_phrase(self, max_sec=30):
        threshold = lambda: max(self.noise * self.sensitivity, 300.0)
        preroll, speech, loud, quiet = [], [], 0, 0
        for frame in self.frames():
            level = rms(frame)
            if not speech:
                preroll = (preroll + [frame])[-10:]           # 300 мс до начала фразы
                if level > threshold():
                    loud += 1
                    if loud >= 3:
                        speech = list(preroll)
                else:
                    loud = 0
                    # фон подстраивается только по тихим кадрам, иначе начало фразы поднимет порог выше голоса
                    self.noise = 0.95 * self.noise + 0.05 * level
                continue
            speech.append(frame)
            quiet = quiet + 1 if level < 0.6 * threshold() else 0   # конец фразы ищем с запасом
            if quiet >= self.silence_frames or len(speech) * FRAME >= max_sec * RATE:
                audio = np.concatenate(speech[: len(speech) - quiet + 10])     # +300 мс, чтобы не съесть конец слова
                if len(audio) >= 0.5 * RATE:
                    return audio
                preroll, speech, loud, quiet = [], [], 0, 0


def rms(frame):
    return float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))


# ---------------- Речь в текст ----------------

class Transcriber:
    def __init__(self, model_size):
        from faster_whisper import WhisperModel
        print(f"Загружаю Whisper «{model_size}» (в первый раз скачивается, это несколько минут)...")
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")

    # Подсказка: какие слова ждать. С ней «помаши нам» не превращается в «по машинам», а ЛабХаб — в «ПХАП»
    PROMPT = ("Интервью с роботом Джи один. Вопросы роботу: как тебя зовут, кто тебя создал, помаши рукой, "
              "ЛабХаб, МУИТ, Юнитри.")

    def __call__(self, audio):
        segments, _ = self.model.transcribe(audio.astype(np.float32) / 32768.0, language="ru", beam_size=1,
                                            condition_on_previous_text=False, initial_prompt=self.PROMPT)
        text = " ".join(s.text.strip() for s in segments).strip()
        low = text.lower()
        if any(h in low for h in HALLUCINATIONS) or len(re.sub(r"\W", "", text)) < 2:
            return ""
        if low.startswith("интервью с роботом") or "вопросы роботу" in low:     # на шуме Whisper повторяет подсказку
            return ""
        return text


# ---------------- Нейросеть ----------------

class Brain:
    """Разговор с Claude. Ответ приходит потоком и сразу режется на предложения, чтобы робот начинал
    говорить, не дожидаясь конца ответа."""

    def __init__(self, gestures=None):
        import anthropic
        self.anthropic = anthropic
        key = api_key()
        self.client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        self.messages = []
        self.system = load_persona(gestures)

    def ask(self, question, on_sentence):
        self.messages.append({"role": "user", "content": question})
        pending = ""
        try:
            with self.client.beta.messages.stream(
                model=MODEL,
                max_tokens=4000,
                system=self.system,
                messages=self.messages,
                output_config={"effort": "low"},            # живой разговор: быстрее и дешевле
                cache_control={"type": "ephemeral"},        # история разговора кэшируется
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",                        # если модель откажет, ответит запасная
            ) as stream:
                for text in stream.text_stream:
                    pending += text
                    *done, pending = re.split(r"(?<=[.!?…])\s+", pending)
                    for sentence in done:
                        on_sentence(sentence)
                if pending.strip():
                    on_sentence(pending)
                response = stream.get_final_message()
        except self.anthropic.AuthenticationError:
            self.messages.pop()
            raise RuntimeError("Неверный ключ API. Проверьте переменную ANTHROPIC_API_KEY.")
        except (self.anthropic.RateLimitError, self.anthropic.APIConnectionError, self.anthropic.APIStatusError) as e:
            self.messages.pop()
            print("Ошибка нейросети:", e)
            on_sentence("Извините, у меня связь прервалась. Повторите, пожалуйста, вопрос.")
            return
        if response.stop_reason == "refusal":
            self.messages.pop()
            on_sentence("На этот вопрос я, пожалуй, отвечать не буду. Давайте следующий.")
            return
        self.messages.append({"role": "assistant", "content": echo_content(response.content)})


def api_key():
    """Ключ из окружения, а если его там нет — тот, что сохранён через setx (его видят только новые терминалы)."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as env:
                key = winreg.QueryValueEx(env, "ANTHROPIC_API_KEY")[0]
        except OSError:
            pass
    return key or None


def echo_content(blocks):
    """Ответ кладётся в историю целиком. Если по ходу ответа сработала запасная модель, служебные блоки
    до последней точки переключения (thinking, tool_use) убираются — так требует API."""
    last = max((i for i, b in enumerate(blocks) if b.type == "fallback"), default=-1)
    drop = {"thinking", "redacted_thinking", "tool_use", "fallback"}
    return [b for i, b in enumerate(blocks) if i > last or b.type not in drop]


# ---------------- Текст в голос ----------------

class Voice:
    """Текст в голос (16 кГц, 16 бит, моно).
    Голоса Piper (ru_RU-dmitri-medium и т.п.) работают на этом компьютере, без интернета — это надёжный вариант.
    Голоса Microsoft (ru-RU-DmitryNeural, ru-RU-SvetlanaNeural) звучат живее, но их сервер нередко не отдаёт
    звук; тогда фраза произносится голосом Piper, чтобы робот не замолкал."""

    def __init__(self, voice, rate):
        self.edge_voice = voice if voice.endswith("Neural") else None
        self.rate = rate
        self.piper = load_piper(DEFAULT_PIPER if self.edge_voice else voice)
        from piper import SynthesisConfig
        self.piper_config = SynthesisConfig(length_scale=1 / (1 + int(rate.rstrip("%")) / 100))

    def __call__(self, text):
        if self.edge_voice:
            for _ in range(2):
                try:
                    return self.edge(text)
                except Exception as e:
                    error = e
            print(f"  (голос Microsoft не ответил: {type(error).__name__}, говорю голосом Piper)")
        chunks = list(self.piper.synthesize(text, self.piper_config))
        if not chunks:
            return b""
        return to_16k(b"".join(c.audio_int16_bytes for c in chunks), chunks[0].sample_rate)

    def edge(self, text):
        import edge_tts
        import io
        import av

        async def fetch():
            mp3 = bytearray()
            async for part in edge_tts.Communicate(text, self.edge_voice, rate=self.rate).stream():
                if part["type"] == "audio":
                    mp3 += part["data"]
            return bytes(mp3)

        pcm = bytearray()
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        with av.open(io.BytesIO(asyncio.run(fetch()))) as container:
            for frame in container.decode(audio=0):
                for out in resampler.resample(frame):
                    pcm += out.to_ndarray().tobytes()
            for out in resampler.resample(None):
                pcm += out.to_ndarray().tobytes()
        return bytes(pcm)


def load_piper(name):
    """Голос Piper из models/piper; если его там нет — скачивается один раз (~60 МБ)."""
    from pathlib import Path
    from piper import PiperVoice
    from piper.download_voices import download_voice
    os.makedirs(PIPER_DIR, exist_ok=True)
    model = os.path.join(PIPER_DIR, name + ".onnx")
    if not os.path.exists(model):
        print(f"Скачиваю голос «{name}» (один раз, ~60 МБ)...")
        download_voice(name, Path(PIPER_DIR))
    return PiperVoice.load(model)


def to_16k(pcm, rate):
    import av
    if rate == RATE:
        return pcm
    frame = av.AudioFrame.from_ndarray(np.frombuffer(pcm, dtype=np.int16).reshape(1, -1), format="s16", layout="mono")
    frame.sample_rate = rate
    resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
    return b"".join(out.to_ndarray().tobytes() for out in resampler.resample(frame) + resampler.resample(None))


# ---------------- Динамик ----------------

def init_dds(local_ip):
    """Связь с G1 по DDS; повторный вызов ничего не делает."""
    import unitree_sdk2py.core.channel as channel
    # На Windows сетевую карту надёжнее искать по её IP, а журнал SDK пишет в /tmp, которой здесь нет
    channel.ChannelConfigHasInterface = re.sub(
        r"<Tracing>.*?</Tracing>", "",
        channel.ChannelConfigHasInterface.replace('name="$__IF_NAME__$"', 'address="$__IF_NAME__$"'),
        flags=re.S)
    channel.ChannelFactoryInitialize(0, local_ip)


class RobotSpeaker:
    """Динамик G1: PCM отправляется кусками по 3 секунды, с опережением не больше ~2 секунд."""
    APP = "podcast"

    def __init__(self, local_ip, volume):
        from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
        init_dds(local_ip)
        self.client = AudioClient()
        self.client.SetTimeout(10.0)
        self.client.Init()
        if volume is not None:
            self.client.SetVolume(volume)

    def begin(self):
        self.stream_id = str(int(time.time() * 1000))
        self.busy_until = time.time()

    def next_start(self):
        """Когда зазвучит следующий кусок звука, если отправить его сейчас."""
        return max(self.busy_until, time.time()) + ROBOT_AUDIO_LATENCY

    def play(self, pcm):
        for i in range(0, len(pcm), 96000):
            chunk = pcm[i:i + 96000]
            ahead = self.busy_until - time.time()
            if ahead > 2.0:
                time.sleep(ahead - 2.0)
            code, _ = self.client.PlayStream(self.APP, self.stream_id, chunk)
            if code != 0:
                print("Робот не принял звук, код", code)
            self.busy_until = max(self.busy_until, time.time()) + len(chunk) / (2 * RATE)

    def finish(self):
        time.sleep(max(0.0, self.busy_until - time.time()) + 0.3)
        self.client.PlayStop(self.APP)

    def led(self, r, g, b):
        self.client.LedControl(r, g, b)


class LocalSpeaker:
    def __init__(self):
        import sounddevice as sd
        self.stream = sd.OutputStream(samplerate=RATE, channels=1, dtype="int16")
        self.stream.start()

    def begin(self):
        pass

    def next_start(self):
        return time.time() + 0.05

    def play(self, pcm):
        self.stream.write(np.frombuffer(pcm, dtype=np.int16))

    def finish(self):
        time.sleep(0.3)

    def led(self, r, g, b):
        pass


# ---------------- Жесты ----------------

# Суставы G1 в rt/lowstate и rt/arm_sdk: 12-14 — талия, 15-21 — левая рука, 22-28 — правая.
# В руке по порядку: плечо pitch, roll, yaw, локоть, запястье roll, pitch, yaw.
WAIST, LEFT_ARM, RIGHT_ARM = list(range(12, 15)), list(range(15, 22)), list(range(22, 29))
ARM_SDK_WEIGHT = 29         # q этого незанятого мотора = какая доля управления руками у нашей программы (0..1)
ARM_KP, ARM_KD = 60.0, 1.5  # как в примере Unitree g1_arm7_sdk_dds_example.py
WAIST_KP, WAIST_KD = 200.0, 5.0   # талия держит вес корпуса — жёстче рук (с 60 она «обмякала»: подозрение 19.11)
LEFT_ARM_LIMITS = np.array([(-3.08, 2.67), (-1.58, 2.25), (-2.61, 2.61), (-1.04, 2.09),
                            (-1.97, 1.97), (-1.61, 1.61), (-1.61, 1.61)])     # URDF G1, рад
MIRROR = np.array([1, -1, -1, 1, -1, 1, -1])    # правая рука — зеркало левой: roll и yaw с другим знаком
RIGHT_ARM_LIMITS = np.sort(LEFT_ARM_LIMITS * MIRROR[:, None], axis=1)
MAX_SPEED = 2.0             # рад/с — потолок скорости любого сустава руки (живые жесты человека — 1–3 рад/с)
ROBOT_AUDIO_LATENCY = 0.3   # с — примерно столько звук идёт от отправки до динамика робота

# Кисти Dex3: 7 моторов (0-2 большой палец, 3-6 два пальца). Пределы — из примера Unitree g1_dex3_example.cpp.
HAND_LIMITS = {
    "left": np.array([(-1.05, 1.05), (-0.724, 1.05), (0, 1.75), (-1.57, 0), (-1.75, 0), (-1.57, 0), (-1.75, 0)]),
    "right": np.array([(-1.05, 1.05), (-1.05, 0.742), (-1.75, 0), (0, 1.57), (0, 1.75), (0, 1.57), (0, 1.75)]),
}
HAND_CLOSED = {"left": np.array([0, 0, 0, -1.57, -1.75, -1.57, -1.75]),       # пальцы 3-6 сжаты, палец 0-2 в нуле
               "right": np.array([0, 0, 0, 1.57, 1.75, 1.57, 1.75])}
HAND_KP, HAND_KD = 1.0, 0.1   # мягко: пальцы поддаются, если во что-то упрутся

# Позы руки — абсолютные углы для ЛЕВОЙ руки (правая зеркально), рад:
# плечо pitch (минус — рука вперёд/вверх), roll (плюс — в сторону от корпуса), yaw (плюс — предплечье наружу),
# локоть (плюс — согнуть), запястье roll (поворот ладони), pitch, yaw.
POSES = {
    "низко":    [-0.10, 0.12, 0.00, 1.35, 0.0, 0.0, 0.0],   # рука спокойно у пояса
    "спокойно": [-0.30, 0.18, 0.05, 1.25, 0.0, 0.0, 0.0],   # кисти перед собой
    "объясняю": [-0.65, 0.25, 0.15, 1.05, 0.5, 0.0, 0.0],   # рука вынесена вперёд, ладонь чуть вверх
    "открыто":  [-0.55, 0.55, 0.20, 0.85, 0.8, 0.0, 0.0],   # руки широко вперёд-в стороны, почти прямые, «приглашаю»
    "акцент":   [-0.55, 0.22, -0.05, 1.45, 0.2, 0.0, 0.0],  # кисти собраны перед грудью
    "сомнение": [-0.20, 0.28, 0.40, 1.35, 1.0, 0.0, 0.0],   # локти у корпуса, предплечья наружу, ладони вверх
    "машу":     [-1.25, 0.55, 0.00, 1.50, 0.0, 0.0, 0.0],   # предплечье вверх, кисть выше головы — для взмаха
    "вам":      [-0.85, 0.20, 0.05, 0.70, 0.9, 0.0, 0.0],   # рука вытянута к собеседнику, ладонь вверх
    "широко":   [-0.75, 0.62, 0.15, 0.75, 0.5, 0.0, 0.0],   # руки широко в стороны-вперёд
    "чуть":     [-0.65, 0.05, -0.35, 1.45, 0.0, 0.3, 0.0],  # кисти близко друг к другу перед грудью (~16 см)
    "вверх":    [-1.30, 0.30, 0.00, 1.20, 0.3, 0.0, 0.0],   # кисть выше плеча
    "я":        [-0.45, 0.08, -0.42, 1.75, 0.0, 0.0, 0.0],  # кисть к центру груди, ~25 см перед корпусом
    "думаю":    [-0.40, 0.15, -0.10, 1.70, 0.3, 0.0, 0.0],  # кисть у груди
    "качаю":    [-0.60, 0.22, 0.10, 1.10, 0.0, 0.0, 0.0],   # для «нет»: предплечье вперёд, будет качаться
}
# Жест: (поза левой, поза правой, какие руки бьют такт речи, сила такта, сжатие пальцев 0..1, одной рукой?)
# Жесты одной рукой чередуют руки, чтобы было живее.
GESTURES = {
    "привет":   ("низко", "машу", (False, False), 0.0, 0.05, False),
    "открыто":  ("открыто", "открыто", (True, True), 0.6, 0.05, False),
    "объясняю": ("низко", "объясняю", (False, True), 1.0, 0.25, True),
    "акцент":   ("акцент", "акцент", (True, True), 1.3, 0.45, False),
    "сомнение": ("сомнение", "сомнение", (True, True), 0.4, 0.05, False),
    "вам":      ("низко", "вам", (False, True), 0.5, 0.05, True),
    "я":        ("низко", "я", (False, False), 0.0, 0.30, False),
    "широко":   ("широко", "широко", (True, True), 0.5, 0.05, False),
    "чуть":     ("чуть", "чуть", (True, True), 0.4, 0.50, False),
    "вверх":    ("низко", "вверх", (False, True), 0.5, 0.30, True),
    "ура":      ("вверх", "вверх", (True, True), 0.6, 0.05, False),
    "думаю":    ("низко", "думаю", (False, False), 0.0, 0.40, False),
    "нет":      ("низко", "качаю", (False, False), 0.0, 0.20, True),
    "спокойно": ("спокойно", "спокойно", (True, True), 0.5, 0.25, False),
}
OSCILLATE = {"машу": (0.30, 1.0), "качаю": (0.22, 1.2)}   # поза: (размах поворота предплечья, рад; частота, Гц)
# Удар такта (для левой руки): локоть сгибается, плечо подаётся вперёд, кисть «кивает» — на ударных слогах
BEAT = np.array([-0.10, 0.02, 0.0, 0.22, 0.0, 0.12, 0.0])
# Рабочая зона жестов (для левой руки), рад — уже, чем упоры: рука не поднимается выше ~65°,
# не заходит внутрь к корпусу, локоть не сгибается до упора
COMFORT = np.array([(-1.35, 0.35), (0.0, 0.65), (-0.45, 0.45), (0.60, 1.80), (-1.0, 1.0), (-0.4, 0.4), (-0.4, 0.4)])
# Габариты G1 для защиты от столкновений, м (x — вперёд, y — влево, z — вверх; примерно, с запасом):
# локти и кисти не должны заходить в корпус и голову, кисти — сближаться ближе MIN_HANDS
SHOULDER_POS = np.array([0.0, 0.15, 1.05])                 # левое плечо
UPPER_ARM, FOREARM = 0.22, 0.24
TORSO_BOX = np.array([(-0.12, 0.14), (-0.11, 0.11), (0.55, 1.12)])
HEAD = (np.array([0.0, 0.0, 1.22]), 0.13)
MIN_HANDS = 0.12
ELBOW_COMFORT = COMFORT[3, 1]
POSE_SPRING = 8.0          # рад/с — «пружина» между позами: переход ~0,5 с с плавным разгоном и торможением
BEAT_LEAD = 0.15            # с — жест чуть опережает ударный слог, как у людей
WAVE_HOLD = 1.8             # с — взмах «привет» длится не меньше этого, даже если фраза короткая


def _wave(t, hz, phase=0.0):
    return math.sin(2 * math.pi * hz * t + phase)


MIN_HOLD = 1.1              # с — один жест держится не меньше этого, чтобы руки успевали дойти до позы
MAX_LATE = 0.6              # с — если жест не успевает к своему слову на столько, он пропускается


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def arm_points(q_conv, right=False):
    """Плечо, локоть, кисть (м) по углам руки в системе «как для левой». Примерная кинематика G1."""
    pitch, roll, yaw, elbow = q_conv[:4]
    rot = _ry(pitch) @ _rx(roll) @ _rz(yaw)
    sh = SHOULDER_POS.copy()
    el = sh + rot @ np.array([0.0, 0.0, -UPPER_ARM])
    hand = el + rot @ _ry(-elbow) @ np.array([0.0, 0.0, -FOREARM])
    if right:
        flip = np.array([1.0, -1.0, 1.0])
        return sh * flip, el * flip, hand * flip
    return sh, el, hand


def arms_collide(left_conv, right_conv):
    """Заходят ли локти/кисти в корпус или голову, сближаются ли кисти слишком сильно."""
    hands = []
    for q, right in ((left_conv, False), (right_conv, True)):
        _, el, hand = arm_points(q, right)
        hands.append(hand)
        for pt in (el, (el + hand) / 2, hand):
            if all(TORSO_BOX[i, 0] <= pt[i] <= TORSO_BOX[i, 1] for i in range(3)):
                return True
            if np.linalg.norm(pt - HEAD[0]) < HEAD[1]:
                return True
    return np.linalg.norm(hands[0] - hands[1]) < MIN_HANDS


def speech_envelope(pcm, step=0.04):
    """Громкость фразы по 40-мс кадрам, 0..1 — по ней руки бьют такт на ударных слогах."""
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    n = int(RATE * step)
    k = len(x) // n
    if k == 0:
        return np.zeros(1)
    level = np.sqrt((x[: k * n].reshape(k, n) ** 2).mean(axis=1))
    env = np.clip(level / (np.percentile(level, 95) + 1e-6), 0.0, 1.0)
    return np.convolve(env, np.ones(3) / 3, mode="same")


def _smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def fast_crc(words):
    """То же, что CRC._crc_py из unitree_sdk2py (CRC-32/MPEG-2 по словам), но через таблицу — в сотни раз быстрее.
    На Linux SDK считает CRC библиотекой на C, а на Windows — побитово на Python, это слишком медленно для 50 Гц."""
    crc = 0xFFFFFFFF
    for w in words:
        for shift in (24, 16, 8, 0):
            crc = ((crc << 8) & 0xFFFFFFFF) ^ _CRC_TABLE[((crc >> 24) ^ (w >> shift)) & 0xFF]
    return crc


def _crc_table():
    table = []
    for i in range(256):
        c = i << 24
        for _ in range(8):
            c = ((c << 1) ^ 0x04C11DB7) if c & 0x80000000 else (c << 1)
        table.append(c & 0xFFFFFFFF)
    return table


_CRC_TABLE = _crc_table()


class RobotBody:
    """Суставы G1 по DDS: читает положение рук (rt/lowstate) и кистей Dex3, отправляет команды жестов.
    Талию ВСЕГДА держим (WAIST_KP/KD): rt/arm_sdk забирает у робота и талию. 24.11 стоя без удержания талии корпус при
    весе 1 начал заваливаться вбок (3,6° за 0,7 с); 19.11 слабое удержание (kp 60) — вероятная причина тряски.
    hold_waist=False оставлено только для опытов. Полное состояние хранится в self.full для ArmMonitor."""

    def __init__(self, local_ip, hold_waist=True):
        self.hold_waist = hold_waist
        self.full, self.log = None, None
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__MotorCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_, LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
        init_dds(local_ip)
        self.HandCmd_, self.new_motor_cmd = HandCmd_, unitree_hg_msg_dds__MotorCmd_
        self.crc = CRC()
        if sys.platform != "linux":
            self.crc._crc_py = fast_crc
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.arm, self.arm_time = None, 0.0
        self.hands, self.hand_time = {}, {}
        self.arm_pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self.arm_pub.Init()
        self.state_sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.state_sub.Init(self._on_state, 10)
        self.hand_pub, self.hand_sub = {}, {}
        for side in ("left", "right"):
            self.hand_pub[side] = ChannelPublisher(f"rt/dex3/{side}/cmd", HandCmd_)
            self.hand_pub[side].Init()
            self.hand_sub[side] = ChannelSubscriber(f"rt/lf/dex3/{side}/state", HandState_)
            self.hand_sub[side].Init(lambda msg, s=side: self._on_hand(s, msg), 10)

    def _on_state(self, msg):
        ms = msg.motor_state[:29]
        self.full = {"q": np.array([m.q for m in ms]), "dq": np.array([m.dq for m in ms]),
                     "tau": np.array([m.tau_est for m in ms]), "temp": np.array([max(m.temperature) for m in ms]),
                     "rpy": np.array(msg.imu_state.rpy, dtype=float), "time": time.time()}
        self.arm, self.arm_time = self.full["q"], self.full["time"]

    def _on_hand(self, side, msg):
        if len(msg.motor_state) >= 7:
            self.hands[side], self.hand_time[side] = np.array([m.q for m in msg.motor_state[:7]]), time.time()

    def arm_state(self):
        return None if time.time() - self.arm_time > 0.5 else self.arm.copy()

    def hand_state(self, side):
        return None if time.time() - self.hand_time.get(side, 0) > 0.5 else self.hands[side].copy()

    def send_arm(self, q, weight):
        for j in (WAIST if self.hold_waist else []) + LEFT_ARM + RIGHT_ARM:
            m = self.cmd.motor_cmd[j]
            kp, kd = (WAIST_KP, WAIST_KD) if j in WAIST else (ARM_KP, ARM_KD)
            m.q, m.dq, m.tau, m.kp, m.kd = float(q[j]), 0.0, 0.0, kp, kd
        self.cmd.motor_cmd[ARM_SDK_WEIGHT].q = float(weight)
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.arm_pub.Write(self.cmd)
        if self.log is not None and self.full is not None:
            self.log.append((time.time(), float(weight), np.array(q, dtype=float), self.full))
            if len(self.log) > 6000:                       # храним последние ~2 минуты
                del self.log[:1000]

    def send_hand(self, side, q, release=False):
        motors = []
        for i in range(7):
            m = self.new_motor_cmd()
            m.mode = (i & 0x0F) | (0x01 << 4) | ((1 if release else 0) << 7)   # id, статус, «отпустить»
            m.q = 0.0 if release else float(q[i])
            m.kp, m.kd = (0.0, 0.0) if release else (HAND_KP, HAND_KD)
            motors.append(m)
        self.hand_pub[side].Write(self.HandCmd_(motor_cmd=motors, reserve=[0, 0, 0, 0]))


LOG_DIR = os.path.join(ROOT, "sim_output", "logs")


def wait_still(body, quiet=0.5, timeout=5.0, limit=0.1):
    """Подождать, пока робот замрёт (руки и талия быстрее limit рад/с не двигаются quiet секунд).
    Забирать управление, пока робот сам перестраивает позу, нельзя (24.11: так сработал сторож). True — замер."""
    joints = WAIST + LEFT_ARM + RIGHT_ARM
    still_since, end = None, time.time() + timeout
    while time.time() < end:
        s = body.full
        if s is not None and np.abs(s["dq"][joints]).max() < limit:
            still_since = still_since or time.time()
            if time.time() - still_since >= quiet:
                return True
        else:
            still_since = None
        time.sleep(0.02)
    return False


def save_arm_log(body, name):
    """Журнал команд и реального состояния рук (CSV) — чтобы разобрать, что произошло."""
    import csv
    arm = LEFT_ARM + RIGHT_ARM
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "weight"] + [f"cmd{j}" for j in arm] + [f"q{j}" for j in arm] + [f"dq{j}" for j in arm]
                   + [f"tau{j}" for j in arm] + [f"waist{j}" for j in WAIST] + ["roll", "pitch", "temp_max"])
        t0 = body.log[0][0] if body.log else 0
        for t, weight, cmd, s in body.log:
            w.writerow([f"{t - t0:.3f}", f"{weight:.3f}"] + [f"{x:.4f}" for x in cmd[arm]]
                       + [f"{x:.4f}" for x in s["q"][arm]] + [f"{x:.4f}" for x in s["dq"][arm]]
                       + [f"{x:.3f}" for x in s["tau"][arm]] + [f"{x:.4f}" for x in s["q"][WAIST]]
                       + [f"{s['rpy'][0]:.4f}", f"{s['rpy'][1]:.4f}", f"{s['temp'][arm].max():.0f}"])
    return path


class ArmMonitor:
    """Сторож рук: на каждом шаге сравнивает команду с тем, что реально делает робот, и возвращает причину
    аварийной остановки, если что-то не так (тогда руки сразу отдаются роботу). Ничего не решает «на глаз»:
    дрожь видна как скорость сустава, намного большая, чем мы просили; «обмякание» — как уход талии или наклон корпуса."""
    MAX_EXTRA_SPEED = 0.8       # рад/с — насколько сустав может двигаться быстрее команды
    MAX_LAG = 0.30              # рад — насколько рука может отставать от команды
    MAX_WAIST_DRIFT = 0.06      # рад — уход талии от начального положения
    MAX_TILT = math.radians(4)  # наклон корпуса относительно начала
    MAX_TEMP = 70               # °C
    SHAKE_FLIPS = 6             # смен знака скорости за 0,5 с при |dq| > 0,3 рад/с — это дрожь

    def __init__(self, body):
        self.body = body
        s = body.full
        self.waist0 = s["q"][WAIST].copy()
        self.rpy0 = s["rpy"].copy()
        self.prev_cmd, self.full_since = None, None
        self.dq_hist = []

    def check(self, cmd, weight):
        s = self.body.full
        now = time.time()
        if s is None or now - s["time"] > 0.3:
            return "робот перестал присылать состояние суставов"
        arm = LEFT_ARM + RIGHT_ARM
        speed_now = np.zeros(len(arm)) if self.prev_cmd is None else np.abs(cmd[arm] - self.prev_cmd[arm]) / Gestures.DT
        self.prev_cmd = cmd.copy()
        # рука доезжает с запаздыванием: сравниваем с самой быстрой командой за последние 0,3 с, а не только с текущей
        self.cmd_speeds = (getattr(self, "cmd_speeds", []) + [speed_now])[-15:]
        cmd_speed = np.max(self.cmd_speeds, axis=0)
        if weight < 0.05:
            self.full_since = None
            return None
        dq = s["dq"][arm]
        fast = np.abs(dq) - cmd_speed - self.MAX_EXTRA_SPEED
        # пока управление в основном у робота (вес < 0,5), руки может двигать он сам (например, для равновесия) —
        # это не наша команда и не авария
        if weight >= 0.5 and fast.max() > 0:
            j = arm[int(fast.argmax())]
            return f"сустав {j} движется со скоростью {abs(s['dq'][j]):.2f} рад/с — намного быстрее команды"
        self.full_since = self.full_since or (now if weight > 0.9 else None)
        if self.full_since and now - self.full_since > 0.5:
            lag = np.abs(s["q"][arm] - cmd[arm])
            if lag.max() > self.MAX_LAG:
                return f"сустав {arm[int(lag.argmax())]} отстаёт от команды на {lag.max():.2f} рад"
        drift = np.abs(s["q"][WAIST] - self.waist0).max()
        if drift > self.MAX_WAIST_DRIFT:
            return f"талия сместилась на {math.degrees(drift):.1f}°"
        tilt = np.abs(s["rpy"][:2] - self.rpy0[:2]).max()
        if tilt > self.MAX_TILT:
            return f"корпус наклонился на {math.degrees(tilt):.1f}°"
        hot = s["temp"][arm].max()
        if hot > self.MAX_TEMP:
            return f"мотор руки нагрелся до {hot:.0f} °C"
        self.dq_hist = (self.dq_hist + [dq])[-25:]                 # 0,5 с при 50 Гц
        if len(self.dq_hist) >= 10:
            h = np.array(self.dq_hist)
            strong = np.abs(h) > 0.3
            flips = ((np.sign(h[1:]) != np.sign(h[:-1])) & strong[1:] & strong[:-1]).sum(axis=0)
            if flips.max() >= self.SHAKE_FLIPS:
                return f"дрожь в суставе {arm[int(flips.argmax())]} ({flips.max()} рывков туда-обратно за 0,5 с)"
        return None


class Gestures:
    """Жесты во время ответа, как у человека: на каждую фразу — поза по смыслу (метка от нейросети), руки бьют такт
    на ударных слогах (по громкости этой фразы, синхронно с тем, когда она звучит из динамика), переходы между позами
    плавные. После ответа руки возвращаются в позу, в которой стоял робот, и управление отдаётся обратно роботу.
    Ограничения: рабочая зона COMFORT, упоры URDF, скорость суставов не выше MAX_SPEED."""
    DT = 0.02                    # 50 Гц, как в примерах Unitree

    def __init__(self, body, scale=1.0, hands=True, max_speed=MAX_SPEED, monitor=False, freeze_wrists=False):
        self.body, self.scale, self.use_hands = body, min(max(scale, 0.0), 1.5), hands
        self.max_speed, self.use_monitor = max_speed, monitor
        # сидя кисти лежат на бёдрах: поворот запястья упирает кисть в ногу (19.11 сторож поймал отставание запястья)
        self.freeze_wrists = freeze_wrists
        self.monitor, self.aborted = None, None            # после аварийной остановки жесты больше не включаются
        self.lock = threading.Lock()
        self.thread = None
        self.side = 1                                      # какая рука «объясняет»: 1 — правая, 0 — левая

    def start(self):
        if self.thread and self.thread.is_alive():
            return True
        if self.aborted:
            return False
        rest = self.body.arm_state()
        if rest is None:
            print("  (жесты пропущены: нет данных о положении рук робота)")
            return False
        self.monitor = ArmMonitor(self.body) if self.use_monitor else None
        hands = {s: self.body.hand_state(s) for s in ("left", "right")} if self.use_hands else {}
        self.rest, self.hand_rest = rest, {s: q for s, q in hands.items() if q is not None}
        # всё дальше считаем «как для левой руки»: правую переводим зеркалом туда и обратно
        self.rest_conv = [rest[LEFT_ARM].copy(), rest[RIGHT_ARM] * MIRROR]
        self.zone = [np.column_stack([np.minimum(COMFORT[:, 0], r), np.maximum(COMFORT[:, 1], r)])
                     for r in self.rest_conv]                # исходная поза всегда считается допустимой
        self.pose = [r.copy() for r in self.rest_conv]       # состояние «пружины» поз
        self.pose_v = [np.zeros(7), np.zeros(7)]
        self.phrases = []
        self.stop_flag, self.emergency_flag = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return True

    def say(self, tags, pcm, start):
        """Фраза pcm зазвучит из динамика в момент start (time.time()).
        tags — жесты от нейросети: [(жест, где в тексте 0..1)]; каждый начнётся чуть раньше своего слова."""
        dur, env = len(pcm) / (2 * RATE), speech_envelope(pcm)
        tags = [(t, f) for t, f in tags if t in GESTURES] or [(random.choice(["спокойно", "объясняю", "открыто"]), 0.0)]
        added = []
        with self.lock:
            for n, (tag, frac) in enumerate(tags):
                wanted = start + frac * dur - (0.3 if frac > 0 else 0.0)
                gesture_start = wanted
                if self.phrases:                                         # предыдущий жест надо успеть показать
                    last = self.phrases[-1]
                    gesture_start = max(wanted, last[5] + (WAVE_HOLD if last[2] == "привет" else MIN_HOLD))
                if n > 0 and gesture_start - wanted > MAX_LATE:          # к своему слову уже не успеть — пропустить
                    continue
                if GESTURES[tag][5]:
                    self.side ^= 1
                self.phrases.append((start, dur, tag, env, self.side, gesture_start))
                added.append((gesture_start, tag))
        return added

    def stop(self, emergency=False):
        """Обычная остановка — руки плавно возвращаются. Аварийная (Ctrl+C) — управление сразу отдаётся роботу."""
        if self.thread and self.thread.is_alive():
            if emergency:
                self.emergency_flag.set()
            self.stop_flag.set()
            self.thread.join(timeout=10 if not emergency else 1)

    def _now_phrase(self, now):
        with self.lock:
            current = [ph for ph in self.phrases if ph[5] <= now]
        return current[-1] if current else None

    def _targets(self, now, env):
        """Целевые углы обеих рук (в зеркальной системе) и сжатие пальцев."""
        ph = self._now_phrase(now)
        tag = ph[2] if ph else "спокойно"
        left, right, beats, strength, curl, one_hand = GESTURES[tag]
        names = [left, right]
        if one_hand and ph[4] == 0:                           # на этот раз жест делает левая
            names, beats = [right, left], beats[::-1]
        stroke = 0.0
        if ph:
            k = int((now - ph[0] + BEAT_LEAD) / 0.04)
            if 0 <= k < len(ph[3]) and now < ph[0] + ph[1]:
                stroke = strength * ph[3][k] ** 1.5           # острее на ударных слогах
        targets = []
        for k in range(2):
            want = np.array(POSES[names[k]], dtype=float)
            # пружина: плавный разгон и торможение при смене позы
            acc = POSE_SPRING ** 2 * (want - self.pose[k]) - 2 * POSE_SPRING * self.pose_v[k]
            self.pose_v[k] += acc * self.DT
            self.pose[k] += self.pose_v[k] * self.DT
            q = self.pose[k] + (BEAT * stroke if beats[k] else 0.0)
            if names[k] in OSCILLATE:                         # взмах / «нет»: поворот предплечья вокруг плеча
                amp, hz = OSCILLATE[names[k]]                 # пик скорости amp*2π*hz < MAX_SPEED
                fade = min(1.0, (now - ph[5]) / 0.6) if ph else 0.0
                q = q + np.array([0, 0, amp * _wave(now, hz) * fade, 0, 0, 0, 0])
            q = q + 0.02 * _wave(now, 0.3, 1.7 * k)           # чуть-чуть «живые», даже в паузах
            q = np.clip(q, self.zone[k][:, 0], self.zone[k][:, 1])
            r = self.rest_conv[k]
            if self.freeze_wrists:
                q[4:7] = r[4:7]                               # запястья остаются как были
            targets.append(r + env * self.scale * (q - r))
        for shrink in (0.75, 0.5, 0.25, 0.0):                 # если руки заденут корпус, голову или друг друга —
            if not arms_collide(*targets):                    # жест уменьшается, вплоть до исходной позы
                break
            targets = [r + shrink * (t - r) for r, t in zip(self.rest_conv, targets)]
        return targets, curl

    def _loop(self):
        weight, env = 0.0, 0.0
        cmd = self.rest.copy()
        hand_cmd = {s: q.copy() for s, q in self.hand_rest.items()}
        next_tick = time.perf_counter()
        while True:
            now = time.time()
            if self.emergency_flag.is_set():                       # авария: руки сразу обратно роботу
                for _ in range(5):
                    self.body.send_arm(cmd, 0.0)
                for side in hand_cmd:
                    self.body.send_hand(side, None, release=True)
                return
            if not self.stop_flag.is_set():
                weight = min(1.0, weight + self.DT / 0.3)          # 0,3 с — забираем управление (поза не меняется)
                if weight >= 1.0:
                    env = min(1.0, env + self.DT / 0.7)            # 0,7 с — выход в жесты, чтобы успеть к первой фразе
            else:
                env = max(0.0, env - self.DT / 1.2)                # возвращаемся в исходную позу
                if env == 0.0 and np.abs(cmd - self.rest).max() < 0.02:
                    weight = max(0.0, weight - self.DT / 0.5)      # и только потом отдаём руки роботу
            e = _smooth(env)
            (left, right), curl = self._targets(now, e)
            target = self.rest.copy()
            target[LEFT_ARM] = np.clip(left, LEFT_ARM_LIMITS[:, 0] + 0.05, LEFT_ARM_LIMITS[:, 1] - 0.05)
            target[RIGHT_ARM] = np.clip(right * MIRROR, RIGHT_ARM_LIMITS[:, 0] + 0.05, RIGHT_ARM_LIMITS[:, 1] - 0.05)
            cmd += np.clip(target - cmd, -self.max_speed * self.DT, self.max_speed * self.DT)
            self.body.send_arm(cmd, weight)
            reason = self.monitor.check(cmd, weight) if self.monitor else None
            if reason:                                             # что-то не так — руки сразу роботу, жесты выключить
                self.aborted = reason
                print(f"\n  АВАРИЙНАЯ ОСТАНОВКА РУК: {reason}. Жесты выключены до перезапуска программы.")
                for _ in range(5):
                    self.body.send_arm(cmd, 0.0)
                for side in hand_cmd:
                    self.body.send_hand(side, None, release=True)
                if getattr(self.body, "log", None):
                    print("  Журнал движений:", save_arm_log(self.body, "abort"))
                return
            for k, side in enumerate(("left", "right")):
                if side not in hand_cmd:
                    continue
                c = curl + 0.06 * _wave(now, 0.5, 1.3 * k)                 # пальцы слегка «живые»
                want = self.hand_rest[side] + e * (c * HAND_CLOSED[side] - self.hand_rest[side])
                want = np.clip(want, HAND_LIMITS[side][:, 0], HAND_LIMITS[side][:, 1])
                hand_cmd[side] += np.clip(want - hand_cmd[side], -0.05, 0.05)
                self.body.send_hand(side, hand_cmd[side])
            if self.stop_flag.is_set() and weight == 0.0:
                for side in hand_cmd:
                    self.body.send_hand(side, None, release=True)
                return
            next_tick += self.DT
            time.sleep(max(0.0, next_tick - time.perf_counter()))


# Встроенные жесты Unitree (G1ArmActionClient): метка -> (номер действия, держит ли позу до команды «отпустить»).
# Номера и поведение — из прошивки робота (GetActionList) и примера Unitree g1_arm_action_example.py:
# «держащие» жесты Unitree держит 2 с и затем посылает release arm (99).
BUILTIN_ACTIONS = {
    "вам": (27, True),             # shake_hand — рука протянута к собеседнику
    "рукопожатие": (27, True),
    "открыто": (19, True),         # hug — руки раскрыты, как для объятий
    "сердце": (33, True),          # right_hand_on_heart
    "вверх": (23, True),           # right_hand_up
    "нет": (22, True),             # refuse
    "привет": (26, False),         # wave_above_head
    "ура": (15, True),             # both_hands_up
    "хлопок": (17, False),         # clap
    "любовь": (20, True),          # make_heart_with_both_hands
    "пять": (18, True),            # high_five
}
RELEASE_ARM = 99
# Коды ошибок встроенных жестов (документация Unitree, G1 arm action interface)
ARM_ACTION_ERRORS = {
    7400: "робот ещё выполняет другой жест",
    7401: "рука поднята — нужно сначала её опустить (release arm)",
    7402: "такого жеста нет в прошивке этого робота",
    7404: "в текущем режиме робот жесты не разрешает (например, сидя) — жесты работают, когда робот стоит",
}
BUILTIN_HOLD = 1.5          # с — сколько держать «держащий» жест перед «отпустить» (у Unitree в примере 2 с)
BUILTIN_DONE = 3.5          # с — столько ждём после жеста, который завершается сам (помахать, хлопок)
BUILTIN_GAP = 0.6           # с — пауза между жестами: руки успевают вернуться
BUILTIN_LATE = 1.0          # с — жест, опоздавший к своей фразе больше чем на столько, пропускается
CALM_BUILTIN = ("вам", "открыто", "вверх", "сердце")   # спокойные жесты: ими заменяются повторы и пропуски меток
NO_REPEAT = 2               # жест не повторяется, если был среди стольких последних (кроме «привет»)


class BuiltinGestures:
    """Жесты из встроенных движений Unitree: их выполняет сам контроллер робота (он же держит равновесие).
    Жест на каждое предложение; все жесты идут строго по очереди через один поток: следующий начинается только после
    того, как предыдущий отпущен (иначе «отпустить» от старого жеста оборвало бы новый). Опоздавшие пропускаются."""

    def __init__(self, client):
        self.client = client                  # G1ArmActionClient (или поддельный — в симуляции)
        self.queue = queue.Queue()
        self.cancel = threading.Event()
        self.idle = threading.Event()
        self.idle.set()
        self.history = []                     # последние выбранные жесты — чтобы не повторяться
        self.quiet_until = self.blocked_until = 0.0
        self.done, self.skipped = [], []      # для отчёта: выполненные и пропущенные жесты
        threading.Thread(target=self._worker, daemon=True).start()

    def start(self):
        self.cancel.clear()
        return True

    def say(self, tags, pcm, start):
        """Один жест на предложение: первая встроенная метка от Claude. Если метки нет или такой жест только что
        был — случайный спокойный жест из тех, что давно не показывались (чтобы не было одного и того же подряд)."""
        if time.time() < self.blocked_until:      # робот только что сказал, что в этом режиме жесты нельзя
            return []
        tag = next((t for t, _ in tags if t in BUILTIN_ACTIONS), None)
        recent = self.history[-NO_REPEAT:]
        if tag is None or (tag in recent and tag != "привет"):
            fresh = [t for t in CALM_BUILTIN if t not in recent] or list(CALM_BUILTIN)
            tag = random.choice(fresh)
        self.history.append(tag)
        self.idle.clear()
        self.queue.put((max(time.time(), start - 0.2), start + len(pcm) / (2 * RATE), tag))
        return [(start, tag)]

    def _wait(self, until):
        while time.time() < until:
            if self.cancel.wait(min(0.05, max(0.0, until - time.time()))):
                return False
        return not self.cancel.is_set()

    def _worker(self):
        while True:
            try:
                at, phrase_end, tag = self.queue.get(timeout=0.2)
            except queue.Empty:
                if self.queue.empty():
                    self.idle.set()
                continue
            if self.cancel.is_set():
                continue
            if not self._wait(at):
                continue
            if time.time() - at > BUILTIN_LATE or time.time() > phrase_end:   # фраза уже прошла — не догонять
                self.skipped.append(tag)
                continue
            action, hold = BUILTIN_ACTIONS[tag]
            try:
                code = self.client.ExecuteAction(action)
            except Exception as e:
                print(f"  (жест «{tag}» не отправлен: {e})")
                continue
            if code in ARM_ACTION_ERRORS:
                if time.time() > self.quiet_until:
                    print(f"  (жест «{tag}» не выполнен: {ARM_ACTION_ERRORS[code]})")
                if code == 7404:                      # в этом режиме (например, сидя) жесты запрещены —
                    self.quiet_until = time.time() + 20   # не дёргать робота 20 с, потом попробовать снова
                    self.blocked_until = self.quiet_until
                continue
            if code != 0:
                print(f"  (робот не выполнил жест «{tag}», код {code})")
                continue
            self.done.append((time.time(), tag))
            if hold:
                self._wait(time.time() + BUILTIN_HOLD)
                self._release()
            else:
                self._wait(time.time() + BUILTIN_DONE)
            self._wait(time.time() + BUILTIN_GAP)

    def _release(self):
        try:
            self.client.ExecuteAction(RELEASE_ARM)
        except Exception:
            pass

    def stop(self, emergency=False):
        """Обычная остановка — дождаться, пока жесты из очереди закончатся. Аварийная (Ctrl+C) — сразу «отпустить»."""
        if emergency:
            self.cancel.set()
            while not self.queue.empty():
                self.queue.get_nowait()
            self._release()
            return
        self.idle.wait(timeout=15)


class NoGestures:
    def start(self):
        return False

    def say(self, tags, pcm, start):
        return []

    def stop(self, emergency=False):
        pass


def speaker_stop(speaker):
    """Сразу оборвать звук на роботе (при Ctrl+C)."""
    client = getattr(speaker, "client", None)
    if client is not None:
        try:
            client.PlayStop(RobotSpeaker.APP)
        except Exception:
            pass


def qget(q):
    """queue.get(), который можно прервать Ctrl+C (в Windows обычный get без таймаута Ctrl+C не замечает)."""
    while True:
        try:
            return q.get(timeout=0.2)
        except queue.Empty:
            pass


# ---------------- Ведущий ----------------

def answer(question, brain, voice, speaker, gestures=None, t0=None):
    """Нейросеть пишет ответ в одном потоке, голос синтезируется и играет в другом, руки жестикулируют в третьем.
    t0 — когда закончился вопрос: тогда в конце печатается, через сколько робот заговорил."""
    gestures = gestures or NoGestures()
    t0 = t0 or time.time()
    first_voice = None
    sentences, errors = queue.Queue(), []

    def think():
        try:
            brain.ask(question, lambda s: sentences.put(s.strip()) if s.strip() else None)
        except Exception as e:
            errors.append(e)
        finally:
            sentences.put(None)

    threading.Thread(target=think, daemon=True).start()
    speaker.begin()
    first, pending = True, []
    try:
        while (sentence := qget(sentences)) is not None:
            tags, text = split_gesture(sentence)
            if not text:                            # метки без текста — относятся к следующей фразе
                pending += [t for t, _ in tags]
                continue
            tags, pending = [(t, 0.0) for t in pending] + tags, []
            if first:
                speaker.led(255, 255, 255)
                gestures.start()
                first = False
            try:
                pcm = voice(text)
            except Exception as e:                  # одна неудачная фраза не должна останавливать подкаст
                print("  Робот:", text, "  (не удалось озвучить:", e, ")")
                continue
            if pcm:
                start = speaker.next_start()
                first_voice = first_voice or start - t0
                shown = gestures.say(tags, pcm, start)
                print("  Робот:", text, " ".join(f"[{t}]" for _, t in shown) if shown else "")
                speaker.play(pcm)
        speaker.finish()
        if first_voice:
            print(f"  (робот заговорил через {first_voice:.1f} с после конца вопроса)")
    except KeyboardInterrupt:
        gestures.stop(emergency=True)               # Ctrl+C — руки сразу отдаются роботу, без плавного возврата
        speaker_stop(speaker)
        raise
    finally:
        gestures.stop()
    if errors:
        raise SystemExit(str(errors[0]))


def main(args):
    if not api_key():
        print("Внимание: ANTHROPIC_API_KEY не задан — без ключа нейросеть не ответит.")
    speaker = LocalSpeaker() if args.speaker == "local" else RobotSpeaker(args.ip, args.volume)
    brain, voice = Brain(gesture_mode(args)), Voice(args.voice, args.rate)
    gestures = make_gestures(args)

    if args.text:
        while True:
            question = input("\nВопрос: ").strip()
            if question:
                answer(question, brain, voice, speaker, gestures)

    transcribe = Transcriber(args.whisper)
    mic = LocalMic() if args.mic == "local" else RobotMic(args.ip)
    listener = Listener(mic, args.silence, args.sensitivity)
    print("Замеряю фоновый шум, помолчите секунду...")
    listener.calibrate()
    while True:
        speaker.led(0, 255, 0)                                  # зелёный: слушаю
        print("\nСлушаю...")
        audio = listener.next_phrase()
        t0 = time.time() - args.silence                         # вопрос закончился тогда, пауза — уже после
        speaker.led(0, 0, 255)                                  # синий: думаю
        question = transcribe(audio)
        if not question:
            continue
        print(f"Вопрос: {question}   (распознано за {time.time() - t0 - args.silence:.1f} с)")
        listener.mute()
        try:
            answer(question, brain, voice, speaker, gestures, t0)
        finally:
            listener.unmute()


FSM_NAMES = {0: "без момента (ZeroTorque)", 1: "демпфирование (Damp)", 3: "сидит (Sit)", 500: "стоит/ходит (500)",
             501: "стоит/ходит (501)", 702: "встаёт из положения лёжа", 706: "присед/подъём",
             801: "стоит/ходит, режим бега (801)", 802: "стоит/ходит, режим бега (802)"}


def robot_mode():
    """Только чтение: режим (FSM) робота — сидит, стоит и т.п."""
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
    try:
        loco = LocoClient()
        loco.SetTimeout(3.0)
        loco.Init()
        code, fsm = loco.GetFsmId()
        return FSM_NAMES.get(fsm, f"FSM {fsm}") if code == 0 else f"не ответил (код {code})"
    except Exception as e:
        return f"не удалось узнать ({e})"


def confirm(prompt):
    """Ответ «ДА» с клавиатуры. По SSH из Windows кириллица может прийти не в UTF-8 — пробуем несколько кодировок.
    Подходят ДА, DA, YES, Y (в любом регистре)."""
    print(prompt, end=" ", flush=True)
    raw = sys.stdin.buffer.readline()
    for enc in ("utf-8", "cp1251", "cp866"):                 # cp1251 «расшифрует» любые байты — пробуем все
        try:
            if raw.decode(enc).strip().upper() in ("ДА", "DA", "YES", "Y"):
                return True
        except UnicodeDecodeError:
            continue
    return False


def gesture_mode(args):
    return "arm" if args.arm_gestures else "builtin" if args.gestures else None


def make_gestures(args):
    mode = gesture_mode(args)
    if mode is None:
        return NoGestures()
    if mode == "builtin":
        from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient
        print("Встроенные жесты Unitree включены. Робот должен стоять в обычном режиме, вокруг — 1 м свободно, "
              "пульт в руке. Остановка — Ctrl+C (руки сразу отпускаются).")
        init_dds(args.ip)
        client = G1ArmActionClient()
        client.SetTimeout(5.0)
        client.Init()
        print("Режим робота:", robot_mode())
        return BuiltinGestures(client)
    print("ВНИМАНИЕ: низкоуровневые жесты (rt/arm_sdk) ЭКСПЕРИМЕНТАЛЬНЫЕ. 19.11.2026 на них G1 сильно затрясло, "
          "он едва не упал. Причина не выяснена — запускать только со страховкой (подвес/человек рядом), пультом в "
          "руке и 1 м свободного места.")
    if input("Чтобы всё равно включить жесты, напечатайте ДА: ").strip().upper() != "ДА":
        print("Жесты выключены.")
        return NoGestures()
    body = RobotBody(args.ip)                                # талия держится жёстко (arm_sdk забирает и её)
    body.log = []                                            # журнал движений — сохраняется при аварийной остановке
    for _ in range(40):                      # ждём данные о суставах до 2 секунд
        if body.arm_state() is not None:
            break
        time.sleep(0.05)
    else:
        print("Робот не присылает положение суставов (rt/lowstate) — жесты отключены.")
        return NoGestures()
    hands = [s for s in ("left", "right") if body.hand_state(s) is not None]
    print("Жесты включены. Кисти Dex3:", ", ".join(hands) if hands else "не найдены, двигаются только руки")
    fingers = "пальцы Dex3 управляются" if args.hands else "пальцы не управляются"
    mode = robot_mode()
    sitting = "сидит" in mode
    print(f"Режим робота: {mode} | размах {args.gesture_scale} | скорость до 1 рад/с | талия не управляется | "
          f"{fingers}{' | запястья не двигаются (сидя)' if sitting else ''} | сторож включён")
    # Безопасные настройки после 19.11: медленнее, без талии, пальцы — только по --hands, сторож ArmMonitor
    return Gestures(body, args.gesture_scale, hands=args.hands, max_speed=1.0, monitor=True, freeze_wrists=sitting)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Робот G1 отвечает на вопросы голосом")
    ap.add_argument("--ip", default="192.168.123.222", help="IP этого компьютера в сети робота")
    ap.add_argument("--mic", choices=["robot", "local"], default="robot", help="чей микрофон слушать")
    ap.add_argument("--speaker", choices=["robot", "local"], default="robot", help="через что говорить")
    ap.add_argument("--text", action="store_true", help="вопросы с клавиатуры вместо микрофона")
    ap.add_argument("--whisper", default="base",
                    help="модель Whisper: base (быстро, ~0,6 с), small (точнее, ~1,7 с), medium (ещё точнее, медленно)")
    ap.add_argument("--voice", default=DEFAULT_PIPER,
                    help="голос: ru_RU-dmitri-medium, ru_RU-denis-medium, ru_RU-ruslan-medium, ru_RU-irina-medium "
                         "(без интернета) или ru-RU-DmitryNeural, ru-RU-SvetlanaNeural (Microsoft, нужен интернет)")
    ap.add_argument("--rate", default="+0%", help="скорость речи, например +10%%")
    ap.add_argument("--volume", type=int, help="громкость робота 0-100")
    ap.add_argument("--silence", type=float, default=0.8, help="пауза в секундах, после которой вопрос закончен")
    ap.add_argument("--sensitivity", type=float, default=3.0, help="во сколько раз голос громче фона")
    ap.add_argument("--gestures", action="store_true",
                    help="встроенные жесты Unitree во время ответа (помахать, рука на сердце, руки вверх...)")
    ap.add_argument("--arm-gestures", action="store_true",
                    help="ЭКСПЕРИМЕНТ: самодельные жесты через rt/arm_sdk (19.11 робота на них затрясло)")
    ap.add_argument("--gesture-scale", type=float, default=0.5, help="только для --arm-gestures: размах жестов")
    ap.add_argument("--hands", action="store_true", help="только для --arm-gestures: двигать и пальцами Dex3")
    try:
        main(ap.parse_args())
    except KeyboardInterrupt:
        print("\nПодкаст остановлен.")
