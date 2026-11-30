# Future implementation

## Deferred: Real-time voice interruption and barge-in

Not attempted, and its test is intentionally not run, in the current work.

**Why it is deferred:** the current free/local voice resources (faster-whisper for speech recognition and Kokoro for
speech) do not reliably support real-time, full-duplex interruption. Doing it properly needs low-latency streaming
speech recognition, voice-activity detection that can tell the patient's voice from the agent's own speaker audio
(echo), and a text-to-speech engine that can be cancelled mid-sentence. The local models transcribe whole recordings,
not a live stream, and cannot run while the speaker is playing without echo feedback.

**What the feature would need:**

- The agent continues speaking even when the patient starts talking; playback must stop immediately when the patient interrupts.
- The microphone must keep capturing speech during playback.
- The system must cancel the current TTS/audio playback and discard the interrupted response.
- The new patient utterance must take priority and be processed as the next turn.
- Avoid echo feedback from the agent's speaker audio.

**Current behaviour instead:** the patient holds the Spacebar (or taps the microphone) to speak. The microphone is off while
the agent speaks, so a turn is never recorded over the agent's voice.
