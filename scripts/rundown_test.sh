#!/usr/bin/env bash
# Full rundown check. Runs ON THE ROBOT. Installs nothing, removes nothing.
#
# Two runtimes are used on purpose:
#   ASR -> sherpa-onnx v2.0.1  (faster transducer decode, RTF ~0.26)
#   TTS -> sherpa-onnx v1.13.x (v2 removed the espeak frontend that Piper needs)
set -uo pipefail

PREFIX=${PREFIX:-/var/opt/robot/data/voice-ctl}
OUT="$PREFIX/testout"
MODELS="$PREFIX/models"
mkdir -p "$OUT" "$OUT/asr-logs"

RT_ASR=$(ls -d "$PREFIX"/sherpa-onnx-v2*-linux-aarch64-* 2>/dev/null | head -1)
[ -n "$RT_ASR" ] || RT_ASR=$(ls -d "$PREFIX"/sherpa-onnx-v*-linux-aarch64-* 2>/dev/null | head -1)
RT_TTS=$(ls -d "$PREFIX"/sherpa-onnx-v1*-linux-aarch64-* 2>/dev/null | head -1)
[ -n "$RT_TTS" ] || RT_TTS="$RT_ASR"

ESP="$MODELS/espeak-ng-data"
# ASR is fastest at 2 threads on this box (4 threads is ~40% slower); TTS likes 4.
ASR_THREADS=${ASR_THREADS:-2}
TTS_THREADS=${TTS_THREADS:-4}

PASS=0; FAIL=0; WARN=0
ok()   { echo "  [PASS] $*"; PASS=$((PASS+1)); }
no()   { echo "  [FAIL] $*"; FAIL=$((FAIL+1)); }
warn() { echo "  [WARN] $*"; WARN=$((WARN+1)); }
hdr()  { echo; echo "=== $* ==="; }
ms()   { date +%s%3N; }

# char-level similarity of two strings, ignoring punctuation and case
sim() { python3 - "$1" "$2" <<'PY'
import sys, re, difflib
def norm(s):
    s = s.lower()
    return re.sub(r"[\s\.,，。！!?？、;；:：'\"\-—]", "", s)
a, b = norm(sys.argv[1]), norm(sys.argv[2])
print("%.2f" % difflib.SequenceMatcher(None, a, b).ratio())
PY
}

wavinfo() { python3 - "$1" <<'PY'
import sys, wave
try:
    w = wave.open(sys.argv[1]); fr = w.getframerate()
    print("%d Hz / %d ch / %.2f s" % (fr, w.getnchannels(), w.getnframes()/fr))
except Exception as e:
    print("unreadable (%s)" % e)
PY
}

# ---------------------------------------------------------------- ASR helper
ASR="$MODELS/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"
ENC=$(ls "$ASR"/encoder-*.int8.onnx 2>/dev/null | head -1); [ -n "$ENC" ] || ENC=$(ls "$ASR"/encoder-*.onnx 2>/dev/null | head -1)
DEC=$(ls "$ASR"/decoder-*.onnx 2>/dev/null | grep -v int8 | head -1); [ -n "$DEC" ] || DEC=$(ls "$ASR"/decoder-*.onnx 2>/dev/null | head -1)
JOI=$(ls "$ASR"/joiner-*.int8.onnx 2>/dev/null | head -1); [ -n "$JOI" ] || JOI=$(ls "$ASR"/joiner-*.onnx 2>/dev/null | head -1)
TOK="$ASR/tokens.txt"

asr_run() { # $1 = wav. sets ASR_TEXT, ASR_RC, ASR_MS
  local wav="$1" log="$OUT/asr-logs/$(basename "${1%.wav}").log"
  local t0 t1
  t0=$(ms)
  LD_LIBRARY_PATH="$RT_ASR/lib" timeout 180 "$RT_ASR/bin/sherpa-onnx" \
    --tokens="$TOK" --encoder="$ENC" --decoder="$DEC" --joiner="$JOI" \
    --num-threads="$ASR_THREADS" "$wav" >"$log" 2>&1
  ASR_RC=$?
  t1=$(ms); ASR_MS=$((t1-t0))
  ASR_TEXT=$(grep -o '"text": "[^"]*"' "$log" | tail -1 | sed 's/^"text": "//; s/"$//')
}

# ---------------------------------------------------------------- TTS helper
tts_run() { # $1 = zh|en, $2 = text, $3 = output wav. sets TTS_RC, TTS_MS
  local lang="$1" text="$2" outp="$3"
  if [ "$lang" = "zh" ]; then
    local d="$MODELS/vits-piper-zh_CN-huayan-medium"
  else
    local d="$MODELS/vits-piper-en_US-lessac-medium"
  fi
  local t0 t1
  t0=$(ms)
  LD_LIBRARY_PATH="$RT_TTS/lib" timeout 180 "$RT_TTS/bin/sherpa-onnx-offline-tts" \
    --vits-model="$(ls "$d"/*.onnx | head -1)" \
    --vits-tokens="$d/tokens.txt" \
    --vits-data-dir="$ESP" \
    --num-threads="$TTS_THREADS" \
    --output-filename="$outp" "$text" >"$outp.log" 2>&1
  TTS_RC=$?
  t1=$(ms); TTS_MS=$((t1-t0))
}

to16k() { ffmpeg -y -loglevel error -i "$1" -ar 16000 -ac 1 -c:a pcm_s16le "$2" 2>/dev/null; }

# ================================================================ sections
hdr "0. layout"
echo "  ASR runtime : ${RT_ASR:-MISSING}"
echo "  TTS runtime : ${RT_TTS:-MISSING}"
echo "  models      : $(ls -1 "$MODELS" 2>/dev/null | tr '\n' ' ')"
echo "  threads     : asr=$ASR_THREADS tts=$TTS_THREADS"
[ -x "$RT_ASR/bin/sherpa-onnx" ] && ok "ASR binary executable" || no "ASR binary missing"
[ -x "$RT_TTS/bin/sherpa-onnx-offline-tts" ] && ok "TTS binary executable" || no "TTS binary missing"
[ -d "$ESP" ] && ok "espeak-ng-data present ($(ls "$ESP" | wc -l) entries)" || no "espeak-ng-data missing"

hdr "1. versions"
echo -n "  ASR runtime: "; LD_LIBRARY_PATH="$RT_ASR/lib" "$RT_ASR/bin/sherpa-onnx-version" 2>&1 | head -1
echo -n "  TTS runtime: "; LD_LIBRARY_PATH="$RT_TTS/lib" "$RT_TTS/bin/sherpa-onnx-version" 2>&1 | head -1

hdr "2. model files"
echo "  encoder: ${ENC##*/}"
echo "  decoder: ${DEC##*/}"
echo "  joiner : ${JOI##*/}"
[ -f "$ENC" ] && [ -f "$DEC" ] && [ -f "$JOI" ] && [ -f "$TOK" ] && ok "all ASR files present" || no "ASR files incomplete"
for d in "$MODELS/vits-piper-en_US-lessac-medium" "$MODELS/vits-piper-zh_CN-huayan-medium"; do
  if [ -f "$d/tokens.txt" ] && ls "$d"/*.onnx >/dev/null 2>&1; then ok "tts model $(basename "$d")"; else no "tts model $(basename "$d") incomplete"; fi
done

hdr "3. TTS english"
tts_run en "Hello, I am the S10 Pro. I can walk, climb stairs, and follow you." "$OUT/en.wav"
if [ $TTS_RC -eq 0 ] && [ -s "$OUT/en.wav" ]; then
  ok "english TTS ${TTS_MS} ms wall -> $(wavinfo "$OUT/en.wav")"
  grep -q "phoneme_codepoints is empty" "$OUT/en.wav.log" && no "phonemiser still broken" || true
else
  no "english TTS failed (rc=$TTS_RC)"; tail -4 "$OUT/en.wav.log" | sed 's/^/        /'
fi

hdr "4. TTS chinese"
tts_run zh "你好，我是山猫S10 Pro，我可以走路和跟随你。" "$OUT/zh.wav"
if [ $TTS_RC -eq 0 ] && [ -s "$OUT/zh.wav" ]; then
  ok "chinese TTS ${TTS_MS} ms wall -> $(wavinfo "$OUT/zh.wav")"
else
  no "chinese TTS failed (rc=$TTS_RC)"; tail -4 "$OUT/zh.wav.log" | sed 's/^/        /'
fi

hdr "5. TTS edge cases"
tts_run zh "向前走三米，然后左转。" "$OUT/zh2.wav"
[ $TTS_RC -eq 0 ] && [ -s "$OUT/zh2.wav" ] && ok "zh short command ($(wavinfo "$OUT/zh2.wav"))" || no "zh short command failed"
tts_run en "Stop. Obstacle ahead, please wait." "$OUT/en2.wav"
[ $TTS_RC -eq 0 ] && [ -s "$OUT/en2.wav" ] && ok "en short command ($(wavinfo "$OUT/en2.wav"))" || no "en short command failed"
tts_run zh "测试一二三四五六七八九十，十九八七六五四三二一。" "$OUT/zh3.wav"
[ $TTS_RC -eq 0 ] && [ -s "$OUT/zh3.wav" ] && ok "zh digits ($(wavinfo "$OUT/zh3.wav"))" || no "zh digits failed"
tts_run en "The battery is at 42 percent. Estimated range is 3 point 5 kilometres." "$OUT/en3.wav"
[ $TTS_RC -eq 0 ] && [ -s "$OUT/en3.wav" ] && ok "en numbers ($(wavinfo "$OUT/en3.wav"))" || no "en numbers failed"
LONG="你好，我已经到达指定位置。前方检测到障碍物，我建议绕行。请确认是否继续前进。"
tts_run zh "$LONG" "$OUT/zh4.wav"
[ $TTS_RC -eq 0 ] && [ -s "$OUT/zh4.wav" ] && ok "zh long utterance ($(wavinfo "$OUT/zh4.wav"))" || no "zh long utterance failed"

hdr "6. resample to 16 kHz for ASR"
for f in en zh zh2 en2 zh3 en3 zh4; do
  if [ -s "$OUT/$f.wav" ]; then
    if to16k "$OUT/$f.wav" "$OUT/${f}16.wav"; then ok "$f -> $(wavinfo "$OUT/${f}16.wav")"; else no "$f resample failed"; fi
  fi
done

hdr "7. TTS -> ASR round trip (intelligibility)"
rt_check() { # $1 = name, $2 = expected text
  local f="$1" exp="$2"
  [ -s "$OUT/${f}16.wav" ] || { no "$f: no audio"; return; }
  asr_run "$OUT/${f}16.wav"
  local s; s=$(sim "$exp" "$ASR_TEXT")
  printf "  %-4s %6s ms  sim=%s\n        in : %s\n        out: %s\n" "$f" "$ASR_MS" "$s" "$exp" "$ASR_TEXT"
  python3 -c "import sys; sys.exit(0 if float('$s')>=0.60 else 1)" && ok "$f intelligible (sim=$s)" || no "$f unintelligible (sim=$s)"
}
rt_check en  "Hello, I am the S10 Pro. I can walk, climb stairs, and follow you."
rt_check zh  "你好，我是山猫S10 Pro，我可以走路和跟随你。"
rt_check zh2 "向前走三米，然后左转。"
rt_check en2 "Stop. Obstacle ahead, please wait."
rt_check zh3 "测试一二三四五六七八九十十九八七六五四三二一"
rt_check en3 "The battery is at 42 percent. Estimated range is 3 point 5 kilometres."
rt_check zh4 "你好，我已经到达指定位置。前方检测到障碍物，我建议绕行。请确认是否继续前进。"

hdr "8. real human speech (bundled test wavs)"
if ls "$ASR"/test_wavs/*.wav >/dev/null 2>&1; then
  for w in "$ASR"/test_wavs/*.wav; do
    b=$(basename "$w")
    asr_run "$w"
    printf "  %-8s rc=%s %6s ms -> \"%s\"\n" "$b" "$ASR_RC" "$ASR_MS" "$ASR_TEXT"
    [ -n "$ASR_TEXT" ] && ok "$b transcribed" || no "$b empty transcript"
  done
else
  no "no bundled test wavs"
fi

hdr "9. ASR determinism (same wav twice)"
if [ -s "$OUT/zh16.wav" ]; then
  asr_run "$OUT/zh16.wav"; A="$ASR_TEXT"
  asr_run "$OUT/zh16.wav"; B="$ASR_TEXT"
  [ "$A" = "$B" ] && ok "greedy decode is deterministic" || warn "two runs differed: \"$A\" vs \"$B\""
fi

hdr "10. edge case: silence"
python3 - "$OUT/silence.wav" <<'PY'
import sys, wave, numpy as np
p=sys.argv[1]; d=np.zeros(16000*2).astype('<i2')
w=wave.open(p,'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(d.tobytes()); w.close()
PY
asr_run "$OUT/silence.wav"
[ -z "$ASR_TEXT" ] && ok "silence -> empty transcript (no hallucination)" || warn "silence hallucinated \"$ASR_TEXT\""

hdr "11. edge case: background noise"
python3 - "$OUT/noise.wav" <<'PY'
import sys, wave, numpy as np
p=sys.argv[1]; rng=np.random.default_rng(0)
d=(rng.normal(0,800,16000*2)).clip(-32768,32767).astype('<i2')
w=wave.open(p,'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(d.tobytes()); w.close()
PY
asr_run "$OUT/noise.wav"
echo "  rc=$ASR_RC  -> \"$ASR_TEXT\""
[ $ASR_RC -eq 0 ] && ok "noise handled without crash" || no "crash on noise (rc=$ASR_RC)"

hdr "12. edge case: very short 0.3 s clip"
ffmpeg -y -loglevel error -i "$OUT/en16.wav" -t 0.3 "$OUT/short.wav" 2>/dev/null
asr_run "$OUT/short.wav"
echo "  rc=$ASR_RC -> \"$ASR_TEXT\""
[ $ASR_RC -eq 0 ] && ok "short clip handled (${ASR_MS} ms)" || no "short clip crashed (rc=$ASR_RC)"

hdr "13. edge case: loud clipping + DC offset"
python3 - "$OUT/clip.wav" "$OUT/en16.wav" <<'PY'
import sys, wave, numpy as np
dst, src = sys.argv[1], sys.argv[2]
w=wave.open(src); n=w.getnframes(); sr=w.getframerate(); ch=w.getnchannels()
d=np.frombuffer(w.readframes(n), dtype='<i2').astype(np.float32)
d=np.clip(d*6.0+3000, -32768, 32767).astype('<i2')
o=wave.open(dst,'wb'); o.setnchannels(ch); o.setsampwidth(2); o.setframerate(sr); o.writeframes(d.tobytes()); o.close()
PY
asr_run "$OUT/clip.wav"
echo "  rc=$ASR_RC -> \"$ASR_TEXT\""
[ $ASR_RC -eq 0 ] && ok "clipped audio did not crash the decoder" || no "crash on clipped audio"

hdr "14. VAD (silence removal)"
VAD="$MODELS/silero_vad.onnx"
if [ -f "$VAD" ] && [ -s "$OUT/en16.wav" ]; then
  # pad the clip with 2 s of silence on both sides; VAD should cut almost all of it
  python3 - "$OUT/padded.wav" "$OUT/en16.wav" <<'PY'
import sys, wave, numpy as np
dst, src = sys.argv[1], sys.argv[2]
w=wave.open(src); sr=w.getframerate(); ch=w.getnchannels()
d=np.frombuffer(w.readframes(w.getnframes()), dtype='<i2')
pad=np.zeros(sr*2, dtype='<i2')
o=wave.open(dst,'wb'); o.setnchannels(ch); o.setsampwidth(2); o.setframerate(sr)
o.writeframes(np.concatenate([pad,d,pad]).tobytes()); o.close()
PY
  LD_LIBRARY_PATH="$RT_ASR/lib" timeout 120 "$RT_ASR/bin/sherpa-onnx-vad" \
    --silero-vad-model="$VAD" "$OUT/padded.wav" "$OUT/vad_out.wav" >"$OUT/vad.log" 2>&1
  if [ $? -eq 0 ] && [ -s "$OUT/vad_out.wav" ]; then
    echo "  before: $(wavinfo "$OUT/padded.wav")"
    echo "  after : $(wavinfo "$OUT/vad_out.wav")"
    python3 - "$OUT/padded.wav" "$OUT/vad_out.wav" <<'PY' && ok "vad removed the padded silence" || no "vad did not trim silence"
import sys, wave
def dur(p):
    w=wave.open(p); return w.getnframes()/w.getframerate()
a,b=dur(sys.argv[1]), dur(sys.argv[2])
sys.exit(0 if b < a - 3.0 else 1)
PY
  else
    no "vad failed"; tail -4 "$OUT/vad.log" | sed 's/^/        /'
  fi
else
  no "vad skipped (model or audio missing)"
fi

hdr "15. end-to-end conversation stub (ASR -> rule -> TTS -> ASR)"
if [ -s "$OUT/zh16.wav" ]; then
  asr_run "$OUT/zh16.wav"; HEARD="$ASR_TEXT"
  echo "  user said   : $HEARD"
  case "$HEARD" in
    *左转*|*左*) REPLY="好的，正在左转。" ;;
    *走*|*前*)   REPLY="好的，正在前进。" ;;
    *停*|*等*)   REPLY="好的，我停下来等你。" ;;
    *)           REPLY="收到，正在执行。" ;;
  esac
  echo "  bot replies : $REPLY"
  tts_run zh "$REPLY" "$OUT/reply.wav"
  if [ $TTS_RC -eq 0 ]; then
    to16k "$OUT/reply.wav" "$OUT/reply16.wav"
    asr_run "$OUT/reply16.wav"
    s=$(sim "$REPLY" "$ASR_TEXT")
    echo "  heard back  : $ASR_TEXT (sim=$s)"
    python3 -c "import sys; sys.exit(0 if float('$s')>=0.45 else 1)" && ok "closed loop works end to end" || warn "closed loop lossy (sim=$s)"
  else
    no "reply synthesis failed"
  fi
fi

hdr "16. resource footprint"
free -m | awk 'NR==2{printf "  RAM used %s MB / %s MB, available %s MB\n",$3,$2,$7}'
echo "  install size: $(du -sh "$PREFIX" 2>/dev/null | cut -f1)  free on /var: $(df -h /var/opt/robot/data | awk 'NR==2{print $4}')"

hdr "summary"
echo "  PASS=$PASS  WARN=$WARN  FAIL=$FAIL"
echo "  artefacts: $OUT"
if [ "$FAIL" -eq 0 ]; then echo "  RESULT: PASS"; exit 0; else echo "  RESULT: FAIL"; exit 1; fi
