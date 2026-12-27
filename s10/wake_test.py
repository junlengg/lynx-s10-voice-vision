#!/usr/bin/env python3
"""S10 wake-word motion test — runs entirely on the robot.

Pipeline: microphone -> sherpa-onnx streaming ASR -> wake word "S10" ->
command phrase -> motion_client.py stand_up / sit_down -> spoken reply.

Everything (ASR, NLU, TTS, motion) executes on the robot; no network beyond
the local robot_server socket.

Usage:
    wake_test.py                 # live microphone (default)
    wake_test.py --wav file.wav  # decode a wav through the same pipeline
    wake_test.py --check         # verify assets and audio devices, no audio

Say: "S10" ... "stand up" / "站起来" ... "sit down" / "坐下".
"""
from __future__ import annotations

import argparse
import array
import base64
import json
import os
import re
import select
import socket
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = Path(os.environ.get("VOICE_PREFIX", "/var/opt/robot/data/voice-ctl"))
MODELS = PREFIX / "models"

RT_ASR = PREFIX / "sherpa-onnx-v2.0.1-linux-aarch64-shared-cpu"
RT_TTS = PREFIX / "sherpa-onnx-v1.13.2-linux-aarch64-shared-cpu"
# Streaming paraformer decodes Mandarin markedly better than the 2023
# bilingual zipformer (which turned 站起来 into 战绩/暂停). Roll back at any time
# with ASR_KIND=zipformer.
ASR_KIND = os.environ.get("ASR_KIND", "paraformer")
ASR_DIR = MODELS / os.environ.get(
    "ASR_MODEL",
    ("sherpa-onnx-streaming-paraformer-bilingual-zh-en" if ASR_KIND == "paraformer"
     else "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"),
)


def asr_model_args() -> list[str]:
    """Model flags shared by the offline binary and the websocket server."""
    if ASR_KIND == "paraformer":
        # int8 keeps the streaming decoder near real time on 2 cores; fall back
        # to the fp32 files if the quantised ones are absent.
        enc = ASR_DIR / "encoder.int8.onnx"
        dec = ASR_DIR / "decoder.int8.onnx"
        if not enc.exists():
            enc = ASR_DIR / "encoder.onnx"
        if not dec.exists():
            dec = ASR_DIR / "decoder.onnx"
        return [
            f"--tokens={ASR_DIR / 'tokens.txt'}",
            f"--paraformer-encoder={enc}",
            f"--paraformer-decoder={dec}",
        ]
    return [
        f"--tokens={ASR_DIR / 'tokens.txt'}",
        f"--encoder={ASR_DIR / 'encoder-epoch-99-avg-1.int8.onnx'}",
        f"--decoder={ASR_DIR / 'decoder-epoch-99-avg-1.onnx'}",
        f"--joiner={ASR_DIR / 'joiner-epoch-99-avg-1.int8.onnx'}",
    ]
ZH_TTS = MODELS / "vits-piper-zh_CN-huayan-medium"
EN_TTS = MODELS / "vits-piper-en_US-lessac-medium"
ESPEAK = MODELS / "espeak-ng-data"
VAD_MODEL = MODELS / "silero_vad.onnx"

ASR_MIC = RT_ASR / "bin" / "sherpa-onnx-microphone"
ASR_FILE = RT_ASR / "bin" / "sherpa-onnx"
WS_SERVER = RT_ASR / "bin" / "sherpa-onnx-online-websocket-server"
TTS_BIN = RT_TTS / "bin" / "sherpa-onnx-offline-tts"
PLAY_DEVICE = os.environ.get("PLAY_DEVICE", "plughw:0,0")
MIC_DEVICE = os.environ.get("MIC_DEVICE", "plughw:1,0")
CHUNK_SECONDS = float(os.environ.get("CHUNK_SECONDS", "3"))
SHM_SOCKET = os.environ.get("SHM_SOCKET", "/dev/shm/media/shm_audio_sock")
# TTS wav cache. /tmp is tmpfs on the robot (wiped on every boot), which forced
# a full 24-phrase re-synthesis at each startup (~2-3 min of saturated CPU).
# Keep the cache on persistent storage instead.
CACHE_DIR = Path(os.environ.get("TTS_CACHE", str(Path.home() / ".cache" / "s10-wake")))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SPEECH_RMS = int(os.environ.get("SPEECH_RMS", "45"))
WS_PORT = int(os.environ.get("WS_PORT", "6006"))
# Endpointer tuning: robot noise floor measured at rms<=31, speech at 90+.
# UTT_END_RMS must stay below UTT_START_RMS (hysteresis). A room with fans sits
# at 40-60, so the old end threshold of 40 kept utterances open for 10 s+.
UTT_START_RMS = int(os.environ.get("UTT_START_RMS", "100"))
UTT_END_RMS = int(os.environ.get("UTT_END_RMS", "70"))
UTT_SILENCE = float(os.environ.get("UTT_SILENCE", "0.6"))
# The shm mic stream arrives very quiet (speech rms ~300-700 vs ~2300 for a
# clean reference wav), which decodes to empty text. Boost before ASR only;
# endpointing keeps using the raw stream so the thresholds stay valid.
ASR_GAIN = float(os.environ.get("ASR_GAIN", "-1"))
# Negative ASR_GAIN means auto: normalise each utterance so its peak lands at
# ASR_TARGET_PEAK (10% of full scale). Quiet speech gets a big boost, loud
# speech is not clipped.
ASR_TARGET_PEAK = float(os.environ.get("ASR_TARGET_PEAK", "0.5")) * 32767
ASR_MAX_GAIN = 20.0
DUMP_UTT = os.environ.get("DUMP_UTT", "") not in ("", "0")
# "S10" does not survive this ASR model (it comes back as 先 / 遇见 / "yes then"),
# so a clear command phrase is accepted on its own. Set VOICE_REQUIRE_WAKE=1 to
# restore the strict two-step wake -> command behaviour.
REQUIRE_WAKE = os.environ.get("VOICE_REQUIRE_WAKE", "0") not in ("", "0")
UTT_MIN_SEC = float(os.environ.get("UTT_MIN_SEC", "0.3"))
UTT_MAX_SEC = float(os.environ.get("UTT_MAX_SEC", "6"))
NO_MOTION = False

ROBOT_IP = os.environ.get("ROBOT_IP", "192.0.2.10")  # set ROBOT_IP to the motion host
MOTION_CLIENT = HERE / "motion_client.py"

WAKE_RE = re.compile(
    r"(s\s*1\s*0|s\s*(?:ten|tan|ton|den)|s\s*[十壹一幺]\s*零?|艾斯|爱思|实战|实十|石战)",
    re.I,
)
STAND_RE = re.compile(r"(站起来|起立|起身|站好|起来|(stand|sand|stan|sten|stend)\s*up"
                      r"|\bstand\b|get\s*up|rise)", re.I)
SIT_RE = re.compile(r"(坐下|蹲下|趴下|坐好|(sit|set|seat|sat|said)\s*down"
                    r"|lie\s*down|lay\s*down|laydown|liedown|slee+p"
                    # The model renders spoken "sit down" as SIX / six down, and
                    # often drops "down" entirely. 谢谢 must stay excluded.
                    r"|\bsix\b|\bsicks\b|\bseeks\b|\bsit\b|\bset\b)", re.I)
STOP_RE = re.compile(r"(停下|停住|别动|停止|等一等|\bstop\b|\bwait\b|freeze)", re.I)
# Purely spoken reply, no motion.
GREET_RE = re.compile(r"(打招呼|问好|自我介绍|你好|您好|嗨|哈喽"
                      r"|\bhello\b|\bhi\b|say\s*hello)", re.I)
# This ASR model mangles "站起来" into "zhàn + jì/qiè" forms: 战绩 战机 战急
# 战警 正及 暂且 藏结. Match that narrow shape only, so 暂停 (pause) still
# falls through instead of standing the robot up.
STAND_FUZZY_RE = re.compile(r"(战|暂|站|占|正|藏)(绩|机|及|急|警|结|且|切|起)")
# Same story for 坐下 (zuò xià): the model renders it as 做项目 / 作下 / 座下.
SIT_FUZZY_RE = re.compile(r"(坐|做|座|作|左)(下|项|想|向|些|霞|呀|着)")
# Evidence-based mishearing overrides — only specific transcripts we know came
# from the wrong command yesterday, added before the broad fuzzy matchers so
# they cannot be swallowed.  Never expand these lists from guesswork.
SIT_MISHEARD = re.compile(
    r"(战绩)",                            # user said 坐下 (zuò xià), ASR said 战绩 (zhàn jì)
)
FIND_RE = re.compile(
    r"(找(我|人)(在|再|咱)?(哪|那|纳)|找找人|找一下人|找个人|看看人"
    r"|人在哪|你在哪|谁在那"
    # Measured paraformer near-homophones of 找人在哪: 找人在 / 找人在你 /
    # 咋人在 / 载人在 / 上人在 / 掌文在. The last syllable is frequently dropped
    # or heard as 你, so the tail is optional in this branch.
    r"|[找咋载掌上看](我|人|文)(在|再|咱)(哪|那|纳|你|里)?"
    r"|\bfind\s+(the\s+)?(person|people|human)\b"
    r"|\bwhere\s+(is|are)\s+(the\s+)?(person|people|you)\b"
    r"|\bwho\s+is\s+there\b|\blook\s+around\b)", re.I)
FOLLOW_RE = re.compile(
    r"(跟着我|跟随我|跟我走|跟着我走|开始跟随|跟我来"
    r"|\bfollow\s+me\b|\bfollow\s+the\s+person\b)", re.I)
# Open-ended Q&A that the offline LLM should answer.  Keep this narrow so
# motion commands and greetings above are not swallowed.
QA_RE = re.compile(
    r"(你是(谁|什么|啥|哪个机器人|什么机器人|啥机器人)"
    r"|你能做(什么|哪些事|什么事)"
    r"|介绍(一下|介绍)(你自己|你|一下)?(自己|一下)?"
    r"|你叫(什么|啥)(名字)?|你来自(哪里|哪儿)"
    r"|你的(功能|特点|能力|作用)是(什么|哪些|啥)"
    r"|S\s*1\s*0(\s*Pro)?\s*(是|你是)(什么|谁|啥)"
    r"|what\s+can\s+you\s+do"
    r"|who\s+are\s+you"
    r"|tell\s+(me\s+)?(me\s+)?(about|me\s+about)\s+yourself"
    r"|what\s+are\s+you)", re.I)

# ---- Offline LLM config (local llama.cpp on RK3576) ----
LLM_BIN = Path(os.environ.get(
    "LLM_BIN", str(Path.home() / "llama" / "llama-b13070" / "llama-cli")))
LLM_MODEL = Path(os.environ.get(
    "LLM_MODEL", str(Path.home() / "llama" / "qwen2.5-1.5b-instruct-q4_k_m.gguf")))
LLM_THREADS = int(os.environ.get("LLM_THREADS", "4"))
LLM_CPU_RANGE = os.environ.get("LLM_CPU_RANGE", "4-7")   # fast cores only
LLM_CTX = int(os.environ.get("LLM_CTX", "2048"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "40"))
LLM_TEMP = float(os.environ.get("LLM_TEMP", "0.3"))
LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "45"))   # seconds
LLM_LOAD_CEILING = float(os.environ.get("LLM_LOAD_CEILING", "5.5"))  # skip if above
LLM_SYS_PROMPT_ZH = (
    "你是S10 Pro陪伴机器人，由云深处科技（DEEP Robotics）开发的山猫四足机器人。"
    "请用简短的中文回答，控制在两句话以内。回答要亲切自然。"
)
LLM_SYS_PROMPT_EN = (
    "You are S10 Pro, a Lynx quadruped companion robot made by DEEP Robotics. "
    "Answer briefly in English, one or two sentences, friendly tone."
)

REPLIES = {
    "wake_zh": "我在，请说。",
    "wake_en": "Yes?",
    "stand_zh": "好的，站起来。",
    "stand_en": "Okay, standing up.",
    "sit_zh": "好的，坐下。",
    "sit_en": "Okay, sitting down.",
    "stop_zh": "好的，停下。",
    "stop_en": "Stopped.",
    "greet_zh": "你好，我是山猫 S10，一只会听你话的四足机器人。",
    "greet_en": "Hello, I am S10, your quadruped robot.",
    "find_front_zh": "我在前面看到你了。",
    "find_front_en": "I can see you in front of me.",
    "find_right_zh": "你在右边，我转过去。",
    "find_right_en": "You are on my right, turning.",
    "find_rear_zh": "你在后面，我转过身去。",
    "find_rear_en": "You are behind me, turning around.",
    "find_left_zh": "你在左边，我转过去。",
    "find_left_en": "You are on my left, turning.",
    "find_none_zh": "没看到人，请到我的前面来。",
    "find_none_en": "I do not see anyone. Please come in front of me.",
    "find_fail_zh": "我转不过去，请检查电池。",
    "find_fail_en": "I could not turn. Please check the battery.",
    "follow_start_zh": "好的，开始跟随。",
    "follow_start_en": "Okay, following you.",
    "follow_dry_zh": "跟随测试，不会移动。",
    "follow_dry_en": "Follow test only. Motion is disabled.",
    "follow_fail_zh": "现在不能跟随，请先站起来，并确保前面只有一个人。",
    "follow_fail_en": "I cannot follow yet. Stand up and leave one person in front of me.",
    "miss_zh": "没听清，请说站起来，或者坐下。",
    "miss_en": "I didn't catch that. Say stand up, or sit down.",
    "think_zh": "让我想想。",
    "think_en": "Let me think about that.",
    "qa_fallback_zh": "我是S10 Pro，一只会听话的四足机器人。",
    "qa_fallback_en": "I am S10 Pro, a quadruped companion robot.",
}

HAN = re.compile(r"[\u4e00-\u9fff]")


def match_command(text: str) -> str | None:
    """Map a transcript to 'stop' / 'stand_up' / 'sit_down', or None.

    This is the single place deciding what counts as a command, so the wake,
    direct and awaiting paths cannot drift apart.

    Check order matters: hard stop/find first (ambiguity-free), then explicit
    mishearing overrides (evidence-based narrow list that must beat the broad
    fuzzy matchers that would otherwise swallow them), then exact patterns,
    then fuzzy patterns last.  Greet is a pure reply with no motion so it
    comes after all motion commands — "你好 坐下" should sit, not greet.
    """
    if STOP_RE.search(text):
        return "stop"
    if FOLLOW_RE.search(text):
        return "follow_person"
    if FIND_RE.search(text):
        return "find_person"
    # Evidence-based overrides: "战绩" is known to be 坐下 misheard as 战绩.
    # Must come before STAND_FUZZY_RE or that broad pattern eats it first.
    if SIT_MISHEARD.search(text):
        return "sit_down"
    if SIT_RE.search(text) or SIT_FUZZY_RE.search(text):
        return "sit_down"
    if STAND_RE.search(text) or STAND_FUZZY_RE.search(text):
        return "stand_up"
    if GREET_RE.search(text):
        return "greet"
    # Open-ended questions last — must not eat motion or greet commands above.
    if QA_RE.search(text):
        return "qa"
    return None


def synth(text: str) -> Path | None:
    """Synthesize text to a cached wav pair (raw + 48 kHz stereo for playback)."""
    if not text:
        return None
    import hashlib
    out = CACHE_DIR / f"wake_tts_{hashlib.md5(text.encode()).hexdigest()[:8]}.wav"
    if not out.exists():
        zh = bool(HAN.search(text))
        voice = ZH_TTS if zh else EN_TTS
        model = next(iter(sorted(voice.glob("*.onnx"))), None)
        if model is None:
            return None
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{RT_TTS}/lib:" + env.get("LD_LIBRARY_PATH", "")
        cmd = [
            str(TTS_BIN),
            f"--vits-model={model}",
            f"--vits-tokens={voice / 'tokens.txt'}",
            f"--vits-data-dir={ESPEAK}",
            "--num-threads=4",
            f"--output-filename={out}",
            text,
        ]
        try:
            # sherpa-onnx-offline-tts forks a child and exits, so subprocess.run
            # returns but an orphan keeps running at 25% CPU.  Spawn a new
            # session group and SIGKILL the whole group after the parent dies.
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, preexec_fn=os.setsid)
            try:
                proc.wait(timeout=60)
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            if proc.returncode != 0:
                return None
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return None
    # The ES8388 codec only accepts 48 kHz stereo; convert once and cache.
    play = CACHE_DIR / f"wake_play_{hashlib.md5(text.encode()).hexdigest()[:8]}.wav"
    if not play.exists():
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out),
                            "-ar", "48000", "-ac", "2", str(play)],
                           check=True, capture_output=True, timeout=60)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
            return out
    return play


def speak(text: str) -> None:
    """Play text on the robot speaker."""
    play = synth(text)
    if play is None:
        return
    for player in ("aplay", "ffplay"):
        try:
            if player == "aplay":
                subprocess.run(["aplay", "-q", "-D", PLAY_DEVICE, str(play)],
                               check=True, timeout=30)
            else:
                subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(play)],
                               check=True, timeout=30)
            return
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue


def _sys_prompt(text: str) -> str:
    """Pick Chinese or English system prompt based on transcript."""
    return LLM_SYS_PROMPT_ZH if HAN.search(text) else LLM_SYS_PROMPT_EN


def _current_loadavg() -> float:
    """One-minute load average from /proc/loadavg."""
    try:
        with open("/proc/loadavg") as fh:
            return float(fh.read().split()[0])
    except (OSError, ValueError):
        return 0.0


def _strip_llm_answer(raw: str) -> str:
    """Extract the real answer line from verbose llama-cli output.

    The CLI prints a banner, the prompt echoed as '> ...', timing info like
    '[ Prompt: 4.1 t/s | Generation: 2.6 t/s ]', an interactive '> ' prompt
    again, and finally 'Exiting...'. We want just the text between the first
    prompt echo and the first '[ ' line.
    """
    lines = raw.splitlines()
    started = False
    collected: list[str] = []
    for line in lines:
        stripped = line.strip()
        # Detect the prompt echo — it starts with '> ' followed by the user text
        if not started and stripped.startswith("> ") and len(stripped) > 3:
            started = True
            continue
        if not started:
            continue
        # Any CLI noise after answer has started ends collection.
        if stripped.startswith("[ ") or stripped.startswith("> ") \
                or stripped == "Exiting..." or stripped.startswith("build ") \
                or stripped.startswith("available commands"):
            break
        # Skip pure blank lines mid-stream
        if not stripped:
            if collected:  # already have content — blank = paragraph break? treat as end
                # Wait — actually blank lines in the answer body are rare for short
                # answers and never happen between answer and '[ Prompt:', so blank
                # after content = we probably hit the separator. But to be safe,
                # look ahead: if the next non-blank line is noise, we break.
                # For simplicity, just continue and let the noise lines stop us.
                pass
            continue
        collected.append(stripped)
    answer = " ".join(collected).strip()
    # Clean: collapse repeated spaces
    answer = re.sub(r"\s+", " ", answer)
    return answer


def run_llm_answer(question: str, lang: str) -> str | None:
    """Run the offline llama-cli to answer *question*. Returns clean answer text.

    Returns None on any failure (timeout, missing binary, CPU too hot).
    CPU is pinned to fast cores 4-7 and watchdog kicks in if loadavg is high.
    """
    if not LLM_BIN.exists() or not LLM_MODEL.exists():
        print(f"[llm] binary or model missing: {LLM_BIN} / {LLM_MODEL}", flush=True)
        return None

    # CPU watchdog: bail out if the robot is already saturated.
    load = _current_loadavg()
    if load > LLM_LOAD_CEILING:
        print(f"[llm] skipping — loadavg {load:.1f} > ceiling {LLM_LOAD_CEILING}", flush=True)
        return None

    env = os.environ.copy()
    ld_path = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{LLM_BIN.parent}:{ld_path}".strip(":")

    sys_prompt = LLM_SYS_PROMPT_ZH if lang == "zh" else LLM_SYS_PROMPT_EN
    cmd = [
        str(LLM_BIN),
        "-m", str(LLM_MODEL),
        "-n", str(LLM_MAX_TOKENS),
        "--temp", str(LLM_TEMP),
        "-t", str(LLM_THREADS),
        "--cpu-range", LLM_CPU_RANGE,
        "-c", str(LLM_CTX),
        "-sys", sys_prompt,
        "-p", question,
    ]

    print(f"[llm] asking: {question!r} (load {load:.1f})", flush=True)
    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=LLM_TIMEOUT, env=env,
        )
    except subprocess.TimeoutExpired:
        print(f"[llm] timed out after {LLM_TIMEOUT}s", flush=True)
        return None

    elapsed = time.monotonic() - start
    if proc.returncode != 0:
        print(f"[llm] exit {proc.returncode}: {proc.stderr[:200]}", flush=True)
        return None

    raw = proc.stdout + "\n" + proc.stderr
    answer = _strip_llm_answer(raw)
    if not answer:
        print(f"[llm] empty answer, {elapsed:.1f}s", flush=True)
        return None
    if len(answer) < 4:
        print(f"[llm] answer too short ({answer!r}), fallback", flush=True)
        return None

    print(f"[llm] answer ({elapsed:.1f}s): {answer}", flush=True)
    return answer


def precache_tts() -> None:
    """Synthesize every known reply once so spoken answers are instant."""
    try:
        os.nice(10)  # keep the audio loop responsive while warming the cache
    except OSError:
        pass
    for text in REPLIES.values():
        try:
            synth(text)
        except Exception:
            return


_MOTION = None


def motion_session():
    """One long-lived MotionClient for the whole service lifetime.

    robot_server puts the robot to sleep when no client heartbeats for ~5 min,
    and after that it ignores motion commands until a power cycle. Heartbeats
    only flow while a client object is alive, so the client must never be
    dropped between commands.
    """
    global _MOTION
    if _MOTION is not None and time.monotonic() - _MOTION.state.last_heartbeat < 10:
        return _MOTION
    if _MOTION is not None:
        print("[motion] heartbeat stale, reconnecting", flush=True)
        _MOTION.close()
        _MOTION = None
    sys.path.insert(0, str(HERE))
    try:
        import motion_client as mc
    except ImportError as exc:
        print(f"[motion] cannot import motion_client: {exc}", flush=True)
        return None
    client = mc.MotionClient(ip=ROBOT_IP)
    if not client.connect():
        print(f"[motion] cannot connect to {ROBOT_IP}", flush=True)
        return None
    if not client.wait_registered(6):
        print("[motion] heartbeat not registered", flush=True)
        client.close()
        return None
    client.settle(0.5)
    print(f"[motion] persistent session up ({ROBOT_IP}), heartbeat 1 Hz", flush=True)
    _MOTION = client
    return client


def run_motion(label: str) -> bool:
    if NO_MOTION:
        print(f"[motion] {label}: skipped (dry run)", flush=True)
        return True
    client = motion_session()
    if client is None:
        return False
    try:
        if label == "stand_up":
            ok = client.stand_up()
        elif label == "sit_down":
            ok = client.sit_down()
        else:
            client.stop()
            ok = True
    except Exception as exc:
        print(f"[motion] {label}: error {exc}", flush=True)
        return False
    print(f"[motion] {label}: {'ok' if ok else 'failed'} | {client.state.describe()}",
          flush=True)
    return ok


TURN_SCRIPT = HERE / "turn_deg.py"
# Camera -> heading error, signed so positive turns left (counter-clockwise).
CAM_TURN_DEG = {"right": -90, "rear": 180, "left": 90}
# Set FIND_TURN=0 to search and answer without moving the body.
FIND_TURN = os.environ.get("FIND_TURN", "1") not in ("", "0")

_SCANNER = None


def scanner():
    """The lazy four-camera scanner; captures run sequentially per sweep."""
    global _SCANNER
    if _SCANNER is not None:
        return _SCANNER
    sys.path.insert(0, str(HERE))
    try:
        import scan_cameras
    except Exception as exc:
        print(f"[find] cannot load the camera scanner: {exc}", flush=True)
        return None
    _SCANNER = scan_cameras.Scanner().start()
    return _SCANNER


def scan_for_person() -> str | None:
    """One clockwise sweep of all four cameras; return the camera that sees a person."""
    warm = scanner()
    if warm is None:
        return None
    hit = warm.scan()
    if hit is None:
        return None
    name, det, _ = hit
    print(f"[find] {name} camera sees a person ({det[0]:.2f})", flush=True)
    return name


_FOLLOWER = None
# Safe initial deployment: voice follow processes sensors and logs intended
# commands, but sends no axis motion until explicitly enabled after validation.
FOLLOW_DRY_RUN = os.environ.get("FOLLOW_DRY_RUN", "1") not in ("", "0")


def follower():
    global _FOLLOWER
    if _FOLLOWER is None:
        sys.path.insert(0, str(HERE))
        import person_follower as pf
        _FOLLOWER = pf.PersonFollower(
            motion_provider=motion_session,
            scanner=scanner(),
            dry_run=NO_MOTION or FOLLOW_DRY_RUN,
        )
    return _FOLLOWER


def stop_following(reason: str) -> bool:
    active = _FOLLOWER is not None and _FOLLOWER.active
    if _FOLLOWER is not None:
        _FOLLOWER.stop(reason)
        print(f"[follow] stop requested: {reason}", flush=True)
    return active


def turn_to_camera(camera: str) -> bool:
    """Rotate the body so `camera` points at the person we just found."""
    degrees = CAM_TURN_DEG.get(camera)
    if not degrees:
        return True                              # already facing them
    client = motion_session()
    if client is None:
        return False
    if client.state.motion_state != 17:
        print(f"[find] standing up first (motion={client.state.motion_state})",
              flush=True)
        if not run_motion("stand_up"):
            return False
    # turn_deg.py needs ROS 2 on its path and is closed-loop on the IMU heading.
    # Its short-lived MotionClient can initially report state 0, so hand over
    # the state confirmed by this service's persistent, heartbeating session.
    env = dict(os.environ)
    env["S10_CONFIRMED_STATE"] = str(client.state.motion_state)
    cmd = (f"source /opt/ros/jazzy/setup.bash && exec python3 {TURN_SCRIPT} "
           f"{degrees}")
    try:
        proc = subprocess.run(["bash", "-c", cmd], capture_output=True,
                              text=True, timeout=120, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"[find] turn failed: {exc}", flush=True)
        return False
    for line in (proc.stdout or "").splitlines():
        if line.startswith("[turn]"):
            print(f"[find] {line}", flush=True)
    return proc.returncode == 0


class Controller:
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.awaiting = False
        self.deadline = 0.0
        self.paused_until = 0.0
        self.jobs = []

    def _lang(self, text: str) -> str:
        return "zh" if HAN.search(text) else "en"

    def handle(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        if self.verbose:
            print(f"[asr] {text}", flush=True)
        now = time.monotonic()
        if now < self.paused_until:
            return

        if not self.awaiting:
            if WAKE_RE.search(text):
                print(f"[wake] {text}", flush=True)
                self.awaiting = True
                self.deadline = now + 12.0
                # The command may arrive in the same utterance: "S10 站起来"
                tail = WAKE_RE.sub(" ", text, count=1)
                if match_command(tail):
                    self.execute(tail)
                else:
                    self.speak_blocking(REPLIES[f"wake_{self._lang(text)}"])
                return
            if not REQUIRE_WAKE and match_command(text):
                print(f"[wake] (direct) {text}", flush=True)
                self.execute(text)
            return

        if now > self.deadline:
            self.awaiting = False
            return

        if match_command(text):
            self.execute(text)
        else:
            lang = self._lang(text)
            print(f"[miss] {text}", flush=True)
            self.speak_blocking(REPLIES[f"miss_{lang}"])
            self.awaiting = False

    def execute(self, text: str) -> None:
        lang = self._lang(text)
        label = match_command(text)
        if label == "follow_person":
            self.follow_person(lang)
            return
        if label == "find_person":
            stop_following("find_person_preempted")
            self.find_person(lang)
            return
        if label == "greet":
            self.awaiting = False
            print("[wake] (greet)", flush=True)
            self.speak_blocking(REPLIES[f"greet_{lang}"])
            self.paused_until = time.monotonic() + 1.0
            return
        if label == "qa":
            self.awaiting = False
            print(f"[wake] (qa): {text}", flush=True)
            # Short "thinking" preamble so the user knows we're working on it.
            self.speak_blocking(REPLIES[f"think_{lang}"])
            answer = run_llm_answer(text, lang)
            if answer:
                self.speak_blocking(answer)
            else:
                self.speak_blocking(REPLIES[f"qa_fallback_{lang}"])
            self.paused_until = time.monotonic() + 1.0
            return
        if label == "stop":
            self.awaiting = False
            was_following = stop_following("voice_stop")
            # During following, zero axis frames halt motion without dropping
            # the stance. The pre-existing joint-damping stop remains unchanged
            # for a stop command issued outside follow mode.
            ok = True if was_following else run_motion(label)
            if not ok:
                print("[motion] software stop reported a failure", flush=True)
            self.speak_blocking(REPLIES[f"stop_{lang}"])
            self.paused_until = time.monotonic() + 1.0
            return
        if label == "stand_up":
            key = "stand"
        elif label == "sit_down":
            key = "sit"
        else:
            self.awaiting = False
            return
        stop_following(f"{label}_preempted")
        self.awaiting = False
        ok = run_motion(label)
        self.speak_blocking(REPLIES[f"{key}_{lang}"])
        self.paused_until = time.monotonic() + 1.0

    def follow_person(self, lang: str) -> None:
        self.awaiting = False
        dry = NO_MOTION or FOLLOW_DRY_RUN
        if not dry:
            client = motion_session()
            if client is None or client.state.motion_state != 17:
                self.speak_blocking(REPLIES[f"follow_fail_{lang}"])
                self.paused_until = time.monotonic() + 1.0
                return
        self.speak_blocking(REPLIES[f"follow_{'dry' if dry else 'start'}_{lang}"])
        try:
            # Do not move during the announcement or its echo-suppression
            # window. Motion and microphone listening become live together.
            follower().start(enable_at=self.paused_until)
        except Exception as exc:
            print(f"[follow] start failed: {exc}", flush=True)
            self.speak_blocking(REPLIES[f"follow_fail_{lang}"])

    def find_person(self, lang: str) -> None:
        """Look through all four cameras, say where the person is, then face them."""
        self.awaiting = False
        if os.environ.get("FIND_DISABLED", "") in ("1", "true", "yes"):
            print("[find] FIND_DISABLED=1 — skipping camera sweep", flush=True)
            self.speak_blocking(REPLIES[f"find_none_{lang}"])
            self.paused_until = time.monotonic() + 1.0
            return
        print("[find] sweeping front -> right -> rear -> left", flush=True)
        camera = scan_for_person()
        self.speak_blocking(REPLIES[f"find_{camera or 'none'}_{lang}"])
        if camera in (None, "front"):
            self.paused_until = time.monotonic() + 1.0
            return
        if not FIND_TURN:
            print(f"[find] turn disabled (FIND_TURN=0); would turn "
                  f"{CAM_TURN_DEG.get(camera)} deg", flush=True)
            self.paused_until = time.monotonic() + 1.0
            return
        ok = turn_to_camera(camera)
        print(f"[find] turn towards {camera}: {'ok' if ok else 'failed'}", flush=True)
        if not ok:
            self.speak_blocking(REPLIES[f"find_fail_{lang}"])
        self.paused_until = time.monotonic() + 1.0

    def speak_blocking(self, text: str) -> None:
        start = time.monotonic()
        speak(text)
        # Do not listen to our own voice: the mic keeps hearing the speaker
        # for a moment after aplay returns (reverb + buffer flush).
        self.paused_until = max(self.paused_until, time.monotonic() + 0.9)
        if self.verbose:
            print(f"[tts] {text} ({time.monotonic() - start:.1f}s)", flush=True)


def check_assets() -> int:
    required = (ASR_FILE, TTS_BIN, ASR_DIR, ZH_TTS, EN_TTS, ESPEAK)
    missing = [p for p in required if not p.exists()]
    for p in (ASR_FILE, TTS_BIN, ASR_DIR, ZH_TTS, EN_TTS, ESPEAK):
        print(f"{'OK  ' if p.exists() else 'MISS'} {p}")
    print(f"{'OK  ' if ASR_MIC.exists() else 'opt '} {ASR_MIC} (streaming mic, unused)")
    print(f"{'OK  ' if WS_SERVER.exists() else 'MISS'} {WS_SERVER} (warm websocket ASR)")
    print(f"mic device : {MIC_DEVICE}")
    print(f"play device: {PLAY_DEVICE}")
    print(f"arecord    : {os.popen('command -v arecord').read().strip() or 'MISSING'}")
    print(f"aplay      : {os.popen('command -v aplay').read().strip() or 'MISSING'}")
    cards = Path("/proc/asound/cards")
    if cards.exists():
        print(cards.read_text().strip())
    for status in sorted(Path("/proc/asound").glob("card*/pcm*c/sub0/status")):
        try:
            state = next(line for line in status.read_text().splitlines()
                         if line.startswith("state"))
        except (StopIteration, OSError):
            continue
        print(f"{status}: {state}")
    print(f"motion_client: {'OK' if MOTION_CLIENT.exists() else 'MISS'} {MOTION_CLIENT}")
    return 0 if not missing else 1


def transcribe_file(wav: Path) -> str:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{RT_ASR}/lib:" + env.get("LD_LIBRARY_PATH", "")
    wav16 = Path(tempfile.gettempdir()) / "wake_asr16.wav"
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav),
                        "-ar", "16000", "-ac", "1", str(wav16)],
                       check=True, capture_output=True, timeout=60)
        source = wav16
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        source = wav
    cmd = [
        str(ASR_FILE),
        *asr_model_args(),
        "--num-threads=2",
        str(source),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    text = ""
    for line in ((proc.stdout or "") + (proc.stderr or "")).splitlines():
        line = line.strip()
        if '"text"' not in line:
            continue
        try:
            text = json.loads(line[line.index("{"):]).get("text", text)
        except (ValueError, json.JSONDecodeError):
            continue
    return text.strip()


class ShmCapture:
    """Read the robot's shared-memory audio stream (gst shmsrc) in fixed chunks.

    The media service owns the ALSA device and republishes the mic as raw
    S16LE 16 kHz mono over /dev/shm/media/shm_audio_sock; a persistent
    gst-launch pipeline feeds PCM on stdout, so chunks never lose the stream.
    """

    def __init__(self, socket_path: str, seconds: float):
        self.socket_path = socket_path
        self.want = int(16000 * 2 * seconds)
        self.proc: subprocess.Popen | None = None

    def _spawn(self) -> None:
        cmd = [
            "gst-launch-1.0", "-q",
            "shmsrc", f"socket-path={self.socket_path}", "is-live=true",
            "!", "audio/x-raw,format=S16LE,rate=16000,channels=1,layout=interleaved",
            "!", "fdsink", "fd=1", "sync=false",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, bufsize=0)

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            self.proc = None

    def chunk(self, path: Path) -> bool:
        if self.proc is None:
            self._spawn()
        want = self.want
        buf = bytearray()
        # Decoding is slower than real time, so drop whatever queued up while
        # the previous chunk was being transcribed and keep only the newest
        # audio. Otherwise the stream drifts seconds behind and phrases are cut.
        while True:
            ready = select.select([self.proc.stdout], [], [], 0)[0]
            if not ready:
                break
            data = self.proc.stdout.read(65536)
            if not data:
                self.close()
                return False
            buf.extend(data)
        if len(buf) > want:
            del buf[:len(buf) - want]
        deadline = time.monotonic() + want / 32000 + 8
        while len(buf) < want:
            remain = deadline - time.monotonic()
            if remain <= 0 or not select.select([self.proc.stdout], [], [], remain)[0]:
                break
            data = self.proc.stdout.read(min(65536, want - len(buf)))
            if not data:
                break
            buf.extend(data)
        if len(buf) < want:
            self.close()
            return False
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(bytes(buf))
        return True


class _WsConn:
    """Minimal RFC6455 websocket client — just enough for sherpa-onnx.

    Client frames are masked; server frames are not. One text frame carries
    one JSON reply from the server.
    """

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.buf = b""

    def handshake(self, host: str, port: int) -> None:
        key = base64.b64encode(os.urandom(16)).decode()
        req = (f"GET / HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
               f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
               f"Sec-WebSocket-Version: 13\r\n\r\n")
        self.sock.sendall(req.encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise EOFError("websocket handshake: eof")
            resp += chunk
        head, _, rest = resp.partition(b"\r\n\r\n")
        if b" 101" not in head:
            raise RuntimeError(f"websocket handshake refused: {head[:80]!r}")
        self.buf = rest

    def send(self, opcode: int, data: bytes) -> None:
        mask = os.urandom(4)
        header = bytearray([0x80 | opcode])
        n = len(data)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", n)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        self.sock.sendall(bytes(header) + mask + masked)

    def _read_exact(self, n: int, deadline: float) -> bytes:
        while len(self.buf) < n:
            remain = deadline - time.monotonic()
            if remain <= 0:
                raise TimeoutError("websocket read timeout")
            self.sock.settimeout(remain)
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("websocket closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def _recv_frame(self, deadline: float) -> tuple[int, bytes]:
        b1, b2 = self._read_exact(2, deadline)
        opcode = b1 & 0x0F
        n = b2 & 0x7F
        if n == 126:
            n = struct.unpack(">H", self._read_exact(2, deadline))[0]
        elif n == 127:
            n = struct.unpack(">Q", self._read_exact(8, deadline))[0]
        data = self._read_exact(n, deadline) if n else b""
        return opcode, data

    def drain_replies(self) -> None:
        while True:
            try:
                opcode, _ = self._recv_frame(time.monotonic() + 0.05)
            except (TimeoutError, EOFError, OSError):
                return
            if opcode == 8:
                raise EOFError("server closed early")

    def collect_until_close(self, timeout: float, grace: float = 0.4) -> str:
        """Read text frames; return the last non-empty text.

        The real server delivers the final text after "Done" but keeps the
        socket open, so waiting for a close would burn the whole timeout.
        Return once no frame at all (empty replies included) arrives for
        `grace` seconds.
        """
        deadline = time.monotonic() + timeout
        text = ""
        last_frame_at = None
        while True:
            if last_frame_at is not None and time.monotonic() - last_frame_at > grace:
                return text
            frame_deadline = deadline
            if last_frame_at is not None:
                frame_deadline = min(frame_deadline, last_frame_at + grace)
            try:
                opcode, data = self._recv_frame(frame_deadline)
            except (TimeoutError, EOFError, OSError):
                return text
            if opcode == 8:
                return text
            last_frame_at = time.monotonic()
            if opcode == 1:
                try:
                    msg = json.loads(data.decode("utf-8", "ignore"))
                    t = (msg.get("text") or "").strip()
                    if t:
                        text = t
                except ValueError:
                    pass


class WsSession:
    """One websocket ASR utterance; audio can be streamed incrementally."""

    def __init__(self, sock: socket.socket, ws: "_WsConn"):
        self.sock = sock
        self.ws = ws
        self.t0 = time.monotonic()

    def audio(self, pcm_s16le: bytes) -> None:
        """Convert S16LE PCM to float32 and send it in 0.5 s frames."""
        samples = array.array("h")
        samples.frombytes(pcm_s16le[: len(pcm_s16le) // 2 * 2])
        payload = array.array("f", [s / 32768.0 for s in samples]).tobytes()
        step = 8000 * 4  # 0.5 s of float32 samples per frame
        for off in range(0, len(payload), step):
            self.ws.send(2, payload[off:off + step])
            self.ws.drain_replies()

    def finish(self, grace: float = 0.4) -> str:
        """Send "Done" and return the final transcript."""
        try:
            self.ws.send(1, b"Done")
            return self.ws.collect_until_close(timeout=10, grace=grace)
        finally:
            self.close()

    def abort(self) -> None:
        self.close()

    def close(self) -> None:
        # A websocket CLOSE frame keeps the server worker from lingering on
        # the dead socket (it only has one worker thread).
        try:
            self.ws.send(8, b"")
        except (OSError, EOFError):
            pass
        try:
            self.sock.close()
        except OSError:
            pass


class WsAsr:
    """Warm streaming ASR: one sherpa-onnx-online-websocket-server process.

    Protocol: binary frames of float32 LE 16 kHz samples, one JSON text reply
    per frame, then a text "Done" message finalizes the utterance. One
    websocket connection per utterance keeps decoder state clean; the model
    itself stays warm in the server process.
    """

    def __init__(self, port: int = WS_PORT):
        self.port = port
        self.proc: subprocess.Popen | None = None
        self.adopted = False

    def available(self) -> bool:
        return WS_SERVER.exists() and ASR_DIR.exists()

    def _alive(self) -> bool:
        if self.proc is not None and self.proc.poll() is None:
            return True
        if self.adopted:
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=1):
                    return True
            except OSError:
                self.adopted = False
        return False

    def start(self) -> bool:
        if not self.available():
            return False
        if self._alive():
            return True
        # Check the port before spawning: a server left over from a previous
        # run keeps :6006 busy, so a fresh spawn would fail to bind and exit.
        # That spawn/die churn costs ~30% CPU per utterance.
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=1):
                self.adopted = True
                self.proc = None
                return True
        except OSError:
            pass
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{RT_ASR}/lib:" + env.get("LD_LIBRARY_PATH", "")
        cmd = [
            str(WS_SERVER),
            f"--port={self.port}",
            *asr_model_args(),
            "--num-work-threads=1",
        ]
        try:
            self.proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
            self.adopted = False
        except OSError:
            self.proc = None
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                # Our spawn died (e.g. port already owned). Adopt a healthy
                # existing server on that port if there is one.
                try:
                    with socket.create_connection(("127.0.0.1", self.port),
                                                  timeout=1):
                        self.adopted = True
                        self.proc = None
                        print("[asr] adopted existing websocket server", flush=True)
                        return True
                except OSError:
                    self.adopted = False
                    return False
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=1):
                    return True
            except OSError:
                time.sleep(0.3)
        return False

    def begin(self) -> WsSession:
        """Open one websocket session for incremental streaming."""
        if not self._alive() and not self.start():
            raise RuntimeError("asr server not running")
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        try:
            ws = _WsConn(sock)
            ws.handshake("127.0.0.1", self.port)
        except BaseException:
            sock.close()
            raise
        return WsSession(sock, ws)

    def decode(self, pcm_s16le: bytes) -> str:
        """Transcribe one utterance of raw S16LE 16 kHz mono PCM."""
        sess = self.begin()
        try:
            sess.audio(pcm_s16le)
            return sess.finish()
        finally:
            sess.close()


class PcmSource:
    """Continuous 16 kHz S16LE mono PCM with a background reader thread.

    source 'shm'  : gst shmsrc feeding an os.pipe
    source 'alsa' : persistent arecord writing to its stdout pipe
    The ring buffer drops the oldest samples when the consumer lags behind
    real time, so recognition always works on near-live audio.
    """

    def __init__(self, source: str, socket_path: str, device: str,
                 max_seconds: float = 12):
        self.source = source
        self.socket_path = socket_path
        self.device = device
        self.max_bytes = int(16000 * 2 * max_seconds)
        self.lock = threading.Lock()
        self.buf = bytearray()
        self.proc: subprocess.Popen | None = None
        self.pipe: int | None = None
        self.dead = threading.Event()

    def start(self) -> None:
        self.dead.clear()
        with self.lock:
            self.buf.clear()
        self._spawn()
        threading.Thread(target=self._reader, daemon=True).start()

    def _spawn(self) -> None:
        if self.source == "shm":
            r, w = os.pipe()
            cmd = ["gst-launch-1.0", "-q",
                   "shmsrc", f"socket-path={self.socket_path}", "is-live=true",
                   "!", "audio/x-raw,format=S16LE,rate=16000,channels=1,layout=interleaved",
                   "!", "fdsink", f"fd={w}", "sync=false"]
            self.proc = subprocess.Popen(cmd, pass_fds=(w,),
                                         stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
            os.close(w)
            self.pipe = r
        else:
            # ALSA path — optional ffmpeg denoise+gate when ALSA_DENOISE=1.
            # The robot's USB mic (card1) has a noise floor of rms≈1100 which
            # is indistinguishable from speech at our naive RMS thresholds,
            # so we chain anlmdn denoiser + agate noise gate to zero out the
            # floor and keep only actual speech reaching the endpointer.
            cmd = ["arecord", "-D", self.device, "-f", "S16_LE", "-r", "16000",
                   "-c", "1", "-q"]
            if os.environ.get("ALSA_DENOISE", "") in ("1", "true", "yes"):
                self._arecord_proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                self._arecord_pid = self._arecord_proc.pid
                # anlmdn reduces broadband noise; agate then gates everything
                # below -27 dBFS.  The USB mic sits at -29.5 dBFS idle; speech
                # rises to -25 ~ -15 dBFS, so threshold=-27 sits right in the gap.
                self.proc = subprocess.Popen(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error",
                     "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "-",
                     "-af", "anlmdn,agate=threshold=-27dB:ratio=100:attack=20:release=300:makeup=0dB",
                     "-f", "s16le", "-ar", "16000", "-ac", "1", "-"],
                    stdin=self._arecord_proc.stdout, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, bufsize=0)
                # Detach arecord's stdout so Python's subprocess wrapper does
                # not close the fd when self._arecord_proc is GC'd; ffmpeg now
                # holds the only pipe reference and reads until EOF.
                self._arecord_proc.stdout = None
            else:
                self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                             stderr=subprocess.DEVNULL, bufsize=0)
            self.pipe = None

    def _read_fd(self) -> bytes:
        if self.pipe is not None:
            return os.read(self.pipe, 65536)
        return os.read(self.proc.stdout.fileno(), 65536)

    def _reader(self) -> None:
        try:
            while not self.dead.is_set():
                data = self._read_fd()
                if not data:
                    self.dead.set()
                    return
                with self.lock:
                    self.buf.extend(data)
                    if len(self.buf) > self.max_bytes:
                        del self.buf[:len(self.buf) - self.max_bytes]
        except OSError:
            self.dead.set()

    def read(self, nbytes: int, timeout: float = 0.25) -> bytes | None:
        """Up to nbytes of PCM; None when the stream died, b'' on timeout."""
        deadline = time.monotonic() + timeout
        while True:
            with self.lock:
                if self.buf:
                    out = bytes(self.buf[:nbytes])
                    del self.buf[:nbytes]
                    return out
                if self.dead.is_set():
                    return None
                remain = deadline - time.monotonic()
            if remain <= 0:
                return b""
            time.sleep(min(0.05, max(0.005, remain)))

    def stop(self) -> None:
        self.dead.set()
        # ALSA_DENOISE spawns a hidden arecord behind ffmpeg — kill both.
        arecord_pid = getattr(self, "_arecord_pid", None)
        if arecord_pid:
            try: os.kill(arecord_pid, signal.SIGKILL)
            except OSError: pass
            self._arecord_pid = None
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            self.proc = None
        if self.pipe is not None:
            try:
                os.close(self.pipe)
            except OSError:
                pass
            self.pipe = None


class Endpointer:
    """RMS hysteresis endpointer over the continuous stream.

    Speech starts after 60 ms above UTT_START_RMS (with 0.6 s pre-roll so the
    first phoneme survives) and the utterance is emitted after UTT_SILENCE
    seconds below UTT_END_RMS, or at UTT_MAX_SEC.
    """

    WBYTES = 960  # 30 ms of S16LE mono

    def __init__(self):
        self.pending = bytearray()
        self.preroll = bytearray()
        self.speech = bytearray()
        self.in_speech = False
        self.start_count = 0
        self.silence_windows = 0

    @staticmethod
    def rms(pcm: bytes) -> int:
        samples = array.array("h")
        samples.frombytes(pcm[: len(pcm) // 2 * 2])
        if not samples:
            return 0
        acc = 0
        for s in samples:
            acc += s * s
        return int((acc / len(samples)) ** 0.5)

    def feed(self, pcm: bytes) -> bytes | None:
        self.pending.extend(pcm)
        while len(self.pending) >= self.WBYTES:
            out = self._window(bytes(self.pending[:self.WBYTES]))
            del self.pending[:self.WBYTES]
            if out is not None:
                return out
        return None

    def _window(self, w: bytes) -> bytes | None:
        level = self.rms(w)
        if not self.in_speech:
            self.preroll.extend(w)
            if len(self.preroll) > 6400:  # 0.2 s
                del self.preroll[:len(self.preroll) - 19200]
            if level >= UTT_START_RMS:
                self.start_count += 1
                if self.start_count >= 2:
                    self.in_speech = True
                    self.speech = bytearray(self.preroll)
                    self.speech.extend(w)
                    self.silence_windows = 0
                    self.preroll.clear()
            else:
                self.start_count = 0
            return None
        self.speech.extend(w)
        if level < UTT_END_RMS:
            self.silence_windows += 1
        else:
            self.silence_windows = 0
        sec = len(self.speech) / 32000.0
        if self.silence_windows >= round(UTT_SILENCE / 0.03) or sec >= UTT_MAX_SEC:
            utt = bytes(self.speech)
            self.in_speech = False
            self.start_count = 0
            self.silence_windows = 0
            self.speech = bytearray()
            if sec >= UTT_MIN_SEC:
                return utt
        return None


def wav_pcm(wav: Path) -> bytes:
    """Decode any wav file to raw S16LE 16 kHz mono PCM."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", str(wav),
             "-ar", "16000", "-ac", "1", "-f", "s16le", "-"],
            check=True, capture_output=True, timeout=60)
        return out.stdout
    except (subprocess.CalledProcessError, FileNotFoundError,
            subprocess.TimeoutExpired):
        with wave.open(str(wav), "rb") as src:
            return src.readframes(src.getnframes())


def audio_source() -> str:
    """Decide audio source: explicit env var, then probe available devices.

    AUDIO_SOURCE=shm   → force shared-memory (vendor audio_node)
    AUDIO_SOURCE=alsa  → force ALSA (MIC_DEVICE, or auto-probed)
    AUDIO_SOURCE=auto  or unset → shm when socket exists, else ALSA

    The shm socket may appear in kernel tables (ss) while its path is not
    resolvable in our mount namespace — always try ALSA when shm open fails.
    """
    explicit = os.environ.get("AUDIO_SOURCE", "").strip().lower()
    if explicit in ("shm", "alsa"):
        return explicit
    # "auto", empty, or any other value: probe
    if Path(SHM_SOCKET).exists():
        return "shm"
    return "alsa"


def list_capture_devices() -> list[str]:
    """Return every ALSA capture device as plughw:CARD,DEVICE (may be busy)."""
    try:
        out = subprocess.run(["arecord", "-l"], capture_output=True, text=True,
                             timeout=10).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    devices = []
    for line in out.splitlines():
        if not line.startswith("card "):
            continue
        card = line.split(":", 1)[0].split()[1]
        if "device " not in line:
            continue
        dev = line.split("device ", 1)[1].split(":", 1)[0]
        devices.append(f"plughw:{card},{dev}")
    return devices


def _try_open(device: str) -> int:
    """Probe whether a capture device opens. Returns rms or -1 on failure."""
    tmp = Path(tempfile.gettempdir()) / "mic_probe.wav"
    try:
        result = subprocess.run(
            ["arecord", "-D", device, "-f", "S16_LE", "-r", "16000",
             "-c", "1", "-q", "-d", "1", str(tmp)],
            check=True, capture_output=True, text=True, timeout=12)
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").lower()
        if "busy" in stderr or "resource" in stderr:
            return -2  # device is held exclusively by another process
        return -1
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return -1
    try:
        return capture_level(tmp)[1]
    except (wave.Error, EOFError, OSError):
        return -1


def probe_level(device: str, seconds: float = 1.0) -> int:
    """Record a short sample and return RMS, or -1 if the device is unusable."""
    return _try_open(device)


def pick_mic(min_rms: int = 25) -> str | None:
    """Find a capture device that opens and is not dead silent.

    Skips devices that are busy (EBUSY) and devices below the RMS threshold.
    Preference order: default MIC_DEVICE first, then every other card.
    """
    devices = list_capture_devices()
    # Try the default first
    if MIC_DEVICE in devices:
        rms = _try_open(MIC_DEVICE)
        if rms >= min_rms:
            return MIC_DEVICE
    for device in devices:
        if device == MIC_DEVICE:
            continue
        rms = _try_open(device)
        if rms >= min_rms:
            return device
    return None


def probe_device_status(device: str) -> tuple[int, str]:
    """Return (rms_or_error, description) for a capture device."""
    rms = _try_open(device)
    if rms >= 0:
        return rms, f"opens rms={rms}"
    if rms == -2:
        return -2, "busy / EBUSY (exclusive lock by other process)"
    return -1, "unusable (no mic element or driver issue)"


def capture_level(path: Path) -> tuple[int, int]:
    with wave.open(str(path), "rb") as src:
        raw = src.readframes(src.getnframes())
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    if not samples:
        return 0, 0
    return max(map(abs, samples)), int((sum(s * s for s in samples) / len(samples)) ** 0.5)


def _config_card0() -> None:
    """Tune ES8388 codec for headphone-jack capture, if that is what we use.

    The robot's USB card1 has a 6-channel mic array; card0 is the ES8388
    headphone codec and usually only carries noise or nothing. But when
    someone has restarted audio_node (or it never started), card0 may be our
    only option, so we make sure the capture mux and gains are reasonable.
    """
    try:
        subprocess.run(["amixer", "-c", "0", "set", "Left Line Mux", "MicL"],
                       capture_output=True, timeout=5)
        subprocess.run(["amixer", "-c", "0", "set", "Right Line Mux", "MicR"],
                       capture_output=True, timeout=5)
        subprocess.run(["amixer", "-c", "0", "set", "Left Channel", "100%"],
                       capture_output=True, timeout=5)
        subprocess.run(["amixer", "-c", "0", "set", "Right Channel", "100%"],
                       capture_output=True, timeout=5)
        subprocess.run(["amixer", "-c", "0", "set", "ALC Capture Function", "Off"],
                       capture_output=True, timeout=5)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass


def boost_pcm(pcm: bytes, gain: float = None) -> bytes:
    """Amplify S16LE samples, clipping at int16 bounds.

    Negative gain (the default, ASR_GAIN=-1) normalises to ASR_TARGET_PEAK.
    """
    if gain is None:
        gain = ASR_GAIN
    if gain == 1:
        return pcm
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    if not samples:
        return pcm
    if gain < 0:
        peak = max(max(samples), -min(samples))
        if peak < 200:  # noise floor only, do not amplify hiss
            return pcm
        gain = min(ASR_MAX_GAIN, ASR_TARGET_PEAK / peak)
        if gain <= 1.0:
            return pcm
    for i, v in enumerate(samples):
        s = int(v * gain)
        samples[i] = -32768 if s < -32768 else (32767 if s > 32767 else s)
    return samples.tobytes()


class Agc:
    """Slow peak tracker giving one stable gain per chunk for the live stream.

    Per-chunk normalisation would make the streaming decoder hear a pumping
    signal, so the gain is smoothed over roughly the last second instead.
    """

    def __init__(self, target: float = ASR_TARGET_PEAK,
                 max_gain: float = ASR_MAX_GAIN) -> None:
        self.target = target
        self.max_gain = max_gain
        self.peak = 0.0

    def apply(self, pcm: bytes) -> bytes:
        samples = array.array("h")
        samples.frombytes(pcm[: len(pcm) // 2 * 2])
        if not samples:
            return pcm
        peak = max(max(samples), -min(samples))
        self.peak = max(peak, self.peak * 0.97)
        if self.peak < 200:
            return pcm
        gain = min(self.max_gain, self.target / self.peak)
        if gain <= 1.0:
            return pcm
        for i, v in enumerate(samples):
            s = int(v * gain)
            samples[i] = -32768 if s < -32768 else (32767 if s > 32767 else s)
        return samples.tobytes()


def dump_utterance(pcm: bytes) -> None:
    if not DUMP_UTT:
        return
    import wave
    out = Path(f"/tmp/wake_utt_{int(time.time())}.wav")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm)
    print(f"[dbg] utterance dumped to {out}", flush=True)


def live_streaming(controller: Controller) -> int:
    """Continuous capture -> endpointed utterances -> warm websocket ASR.

    AUDIO_SOURCE=shm  -> only the shared-memory stream
    AUDIO_SOURCE=alsa -> only ALSA (MIC_DEVICE, or auto-probed)
    AUDIO_SOURCE=auto -> shared memory when its socket exists, else ALSA

    Auto-detects busy devices (EBUSY) and picks the next open mic.  When no
    mic is usable, keeps retrying every 5 s and re-probes the devices so the
    session auto-attach as soon as a mic becomes available.
    """
    source = audio_source()
    device = MIC_DEVICE
    print(f"[live] audio={source} mode=streaming ws=:{WS_PORT} — say 'S10', "
          f"then 'stand up' / 'sit down'", flush=True)
    _config_card0()
    if not NO_MOTION:
        motion_session()
    asr = WsAsr()
    if not asr.start():
        print("[live] streaming ASR unavailable — falling back to chunked mode",
              file=sys.stderr, flush=True)
        return live_chunked(controller)
    print("[asr] warm (websocket server ready)", flush=True)
    threading.Thread(target=precache_tts, daemon=True).start()
    # Cameras are started lazily, only when a "find person" command is actually
    # issued via scan_for_person().  The Scanner holds no ffmpeg subprocesses
    # until the first .scan() call, so it costs zero CPU at idle.
    if os.environ.get("FIND_DISABLED", "") in ("1", "true", "yes"):
        print("[find] disabled (FIND_DISABLED=1)", flush=True)
    src = PcmSource(source, SHM_SOCKET, device)
    src.start()
    ep = Endpointer()
    agc = Agc()
    ring: deque[bytes] = deque(maxlen=5)  # last 1.5 s, sent as preroll
    sess: WsSession | None = None
    warned = False
    dbg_last = 0.0
    try:
        while True:
            if src.dead.is_set():
                detail = "stream ended"
                if source == "shm" and not Path(SHM_SOCKET).exists():
                    detail = f"no shared-memory socket at {SHM_SOCKET}"
                elif source == "alsa":
                    rms, desc = probe_device_status(device)
                    detail = f"{device}: {desc}"
                src.stop()
                if not warned:
                    print(f"[live] capture failed: {detail} — retrying every 5 s",
                          file=sys.stderr, flush=True)
                    warned = True
                time.sleep(5)
                # Re-probe available mics even in shm mode: the vendor may
                # release card1 between retries.
                alt = pick_mic()
                if alt:
                    device = alt
                    if source != "shm":
                        print(f"[live] picked mic {alt} for ALSA fallback", flush=True)
                src.device = device
                src.start()
                ep = Endpointer()
                ring.clear()
                if sess is not None:
                    sess.abort()
                    sess = None
                continue
            pcm = src.read(9600, timeout=0.25)
            if not pcm:
                continue
            if time.monotonic() < controller.paused_until:
                # TTS is playing: drop it so it cannot open an utterance.
                ep = Endpointer()
                ring.clear()
                if sess is not None:
                    sess.abort()
                    sess = None
                continue
            warned = False
            if controller.verbose:
                now = time.monotonic()
                if now - dbg_last > 3.0:
                    dbg_last = now
                    print(f"[dbg] rms={Endpointer.rms(pcm)} "
                          f"speech={ep.in_speech} sess={'y' if sess else 'n'}",
                          flush=True)
            # Stream audio into the ASR while the user is still speaking so
            # only endpointing + "Done" remain after speech ends.
            if sess is None and Endpointer.rms(pcm) >= UTT_START_RMS:
                try:
                    sess = asr.begin()
                    sess.audio(agc.apply(b"".join(ring)))
                except (EOFError, TimeoutError, OSError, RuntimeError) as exc:
                    print(f"[asr] begin failed: {exc}", flush=True)
                    sess = None
                    if not asr.start():
                        return live_chunked(controller)
            if sess is not None:
                if time.monotonic() - sess.t0 > UTT_MAX_SEC + 8:
                    sess.abort()  # runaway session the endpointer never closed
                    sess = None
                else:
                    try:
                        sess.audio(agc.apply(pcm))
                    except (EOFError, TimeoutError, OSError) as exc:
                        print(f"[asr] stream dropped: {exc}", flush=True)
                        sess.abort()
                        sess = None
                        if not asr.start():
                            return live_chunked(controller)
            ring.append(pcm)
            utt = ep.feed(pcm)
            if utt is None:
                continue
            dump_utterance(utt)
            t0 = time.monotonic()
            stream_text = ""
            if sess is not None:
                try:
                    stream_text = sess.finish()
                except (EOFError, TimeoutError, OSError, RuntimeError) as exc:
                    print(f"[asr] decode failed: {exc}", flush=True)
                sess = None
            # The streaming pass already covers the utterance while it is being
            # spoken, so its result is nearly free.  Only fall back to the slow
            # whole-utterance re-decode when the streaming text matches nothing:
            # that is the case where truncation (站起来 -> "战绩") would lose the
            # command.  A matched command skips ~1.5 s of decode.
            text = stream_text if match_command(stream_text) else ""
            if not text:
                if not asr._alive() and not asr.start():
                    return live_chunked(controller)
                try:
                    text = asr.decode(boost_pcm(utt)) or stream_text
                except (EOFError, TimeoutError, OSError, RuntimeError) as exc:
                    print(f"[asr] decode failed: {exc}", flush=True)
                    text = stream_text
                    if not asr._alive() and not asr.start():
                        return live_chunked(controller)
            dt = time.monotonic() - t0
            if controller.verbose:
                print(f"[level] utterance={len(utt) / 32000:.1f}s "
                      f"rms={Endpointer.rms(utt)} decode={dt:.1f}s "
                      f"text={text!r}", flush=True)
            controller.handle(text)
    finally:
        src.stop()
        stop_following("service_exit")


def live_chunked(controller: Controller) -> int:
    """Legacy path: fixed chunks decoded offline (also the fallback).

    AUDIO_SOURCE=shm  -> only the shared-memory stream
    AUDIO_SOURCE=alsa -> only ALSA (MIC_DEVICE, or auto-probed)
    AUDIO_SOURCE=auto -> shared memory when its socket exists, else ALSA
    """
    tmp = Path(tempfile.gettempdir()) / "wake_chunk.wav"
    source = audio_source()
    device = MIC_DEVICE
    print(f"[live] audio={source} chunk={CHUNK_SECONDS:.1f}s — say 'S10', "
          f"then 'stand up' / 'sit down'", flush=True)
    if not NO_MOTION:
        motion_session()
    shm = ShmCapture(SHM_SOCKET, CHUNK_SECONDS) if source != "alsa" else None
    warned = False
    last_probe = 0.0
    while True:
        if shm is not None and Path(SHM_SOCKET).exists():
            ok = shm.chunk(tmp)
            detail = "shared-memory stream not ready"
        elif source == "shm":
            ok, detail = False, f"no shared-memory socket at {SHM_SOCKET}"
        else:
            try:
                subprocess.run(
                    ["arecord", "-D", device, "-f", "S16_LE", "-r", "16000",
                     "-c", "1", "-q", "-d", str(max(1, int(round(CHUNK_SECONDS)))), str(tmp)],
                    check=True, capture_output=True, timeout=CHUNK_SECONDS + 15)
                ok = True
            except FileNotFoundError:
                print("arecord not found", file=sys.stderr)
                return 2
            except subprocess.CalledProcessError as exc:
                err = (exc.stderr or b"").decode("utf-8", "ignore").strip().splitlines()
                ok, detail = False, (err[-1] if err else f"arecord rc={exc.returncode}")
            except subprocess.TimeoutExpired:
                ok, detail = False, "arecord timed out"
            if not ok and source == "auto" and time.monotonic() - last_probe > 10:
                last_probe = time.monotonic()
                alt = pick_mic()
                if alt and alt != device:
                    device = alt
                    print(f"[live] switched microphone to {alt}", flush=True)
        if not ok:
            if not warned:
                print(f"[live] capture failed: {detail} — retrying every 5 s",
                      file=sys.stderr, flush=True)
                warned = True
            time.sleep(5)
            continue
        warned = False
        _, rms = capture_level(tmp)
        if rms < SPEECH_RMS:
            if getattr(controller, "verbose", False):
                print(f"[level] rms={rms} below {SPEECH_RMS}, skipped", flush=True)
            continue
        controller.handle(transcribe_file(tmp))


def main(argv: list[str]) -> int:
    global NO_MOTION
    ap = argparse.ArgumentParser(description="S10 wake-word stand/sit test")
    ap.add_argument("--wav", type=Path, nargs="+",
                    help="decode wav file(s) in order instead of the mic")
    ap.add_argument("--no-motion", action="store_true",
                    help="run ASR/TTS only, never command the robot")
    ap.add_argument("--no-streaming", action="store_true",
                    help="force the legacy chunked/offline path")
    ap.add_argument("--capture", type=float, metavar="SEC",
                    help="capture one chunk from the audio source and report its level")
    ap.add_argument("--probe-mics", action="store_true",
                    help="list capture devices, their levels, and the shared-memory state")
    ap.add_argument("--check", action="store_true", help="verify assets and audio state")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    NO_MOTION = bool(args.no_motion)

    if args.probe_mics:
        print(f"shm socket : {'present' if Path(SHM_SOCKET).exists() else 'absent'} "
              f"({SHM_SOCKET})")
        devices = list_capture_devices()
        if not devices:
            print("capture    : none found")
        for device in devices:
            rms = probe_level(device)
            state = "busy / unavailable" if rms < 0 else f"rms={rms}"
            print(f"capture    : {device:<14} {state}")
        return 0

    if args.capture:
        src = audio_source()
        out = Path(tempfile.gettempdir()) / "wake_capture.wav"
        seconds = max(0.5, args.capture)
        if src == "shm":
            ok = ShmCapture(SHM_SOCKET, seconds).chunk(out)
        else:
            dev = MIC_DEVICE
            if src == "auto" and not Path(SHM_SOCKET).exists():
                dev = pick_mic() or MIC_DEVICE
            ok = subprocess.run(
                ["arecord", "-D", dev, "-f", "S16_LE", "-r", "16000", "-c", "1",
                 "-q", "-d", str(max(1, int(round(seconds)))), str(out)],
                capture_output=True).returncode == 0
        if not ok:
            print(f"[capture] {src}: no audio (socket={SHM_SOCKET})", file=sys.stderr)
            return 2
        peak, rms = capture_level(out)
        print(f"[capture] {src} {seconds:.1f}s peak={peak} rms={rms} file={out}")
        return 0

    if args.check:
        return check_assets()

    controller = Controller(verbose=args.verbose)
    if args.wav:
        asr = None
        if not args.no_streaming:
            asr = WsAsr()
            if not asr.start():
                asr = None
        for path in args.wav:
            t0 = time.monotonic()
            text = ""
            if asr is not None:
                try:
                    text = asr.decode(wav_pcm(path))
                except (EOFError, TimeoutError, OSError, RuntimeError) as exc:
                    print(f"[asr] streaming failed ({exc}); using offline", flush=True)
                    asr = None
            if not text and not asr:
                text = transcribe_file(path)
            print(f"[asr] {path.name}: {text} ({time.monotonic() - t0:.1f}s)",
                  flush=True)
            controller.handle(text)
        return 0
    if args.no_streaming:
        return live_chunked(controller)
    return live_streaming(controller)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
