# Voice-to-motion latency: ~3.5 s to ~1.5 s

Measured from the end of speech to the robot starting to move.

| Stage | Before | After |
|---|---|---|
| Trailing silence before the utterance closes | 0.80 s | 0.40 s |
| ASR decode of a matched command | 2.0–2.2 s | 0.6–0.7 s |
| Motion transition (vendor side) | ~0.5 s | ~0.5 s |
| **Total** | **~3.5 s** | **~1.5 s** |

## Why it was slow

Every utterance was decoded twice: once by the streaming pass while the user
was still speaking, then again from scratch by an offline pass after the
utterance closed. The offline pass existed because streaming decoding
truncated short Mandarin phrases. On the robot's CPU it ran at about real time,
so it added ~2 s to every command.

## What changed

| Change | Effect |
|---|---|
| Run the offline re-decode only when the streaming transcript matches no command | ~−1.4 s per command |
| Silence window 0.8 s -> 0.4 s | −0.4 s |
| Pre-roll 0.6 s -> 0.2 s | −0.1 to −0.3 s |

The streaming pass costs nothing extra because it runs while the user is
talking, so it is now the primary result. The offline pass stays as a safety
net for utterances the streaming pass mangles. All three changes can be
reverted through environment variables.

## Known remaining cost

A short silence window splits phrases into fragments. Each fragment that
matches nothing still triggers the offline pass, which queues work ahead of
the real command. Possible next steps: skip the fallback for fragments under
~1 s, or switch to keyword spotting (sherpa-onnx KWS), which should get
well under a second.
