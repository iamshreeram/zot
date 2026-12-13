# ZBot — System Workflow

This document describes the end-to-end data flow from a person speaking
in a Zoom/Teams meeting to the bot optionally replying.

---

## High-Level Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        Zoom / Teams                             │
│                                                                 │
│   Person speaks  ──►  Zoom enables live captions (DOM text)     │
│                                                                 │
│   Person types   ──►  Zoom chat panel (DOM text)                │
│                                                                 │
│   Bot speaks     ◄──  Hijacked WebRTC mic stream                │
└─────────┬──────────────────┬──────────────────────┬─────────────┘
          │                  │                      ▲
          ▼                  ▼                      │
   ┌─────────────┐   ┌─────────────┐        ┌──────┴──────┐
   │  Captions   │   │    Chat     │        │   Audio     │
   │  Scraper    │   │  Observer   │        │  Injector   │
   └──────┬──────┘   └──────┬──────┘        └──────▲──────┘
          │                  │                      │
          ▼                  ▼                      │
   ┌─────────────────────────────────┐       ┌──────┴──────┐
   │         Bot Manager             │       │   Kyutai    │
   │  (persist, dedup, merge, route) │──────►│    TTS      │
   └──────────────┬──────────────────┘       └─────────────┘
                  │
                  ▼
           ┌─────────────┐
           │   SQLite     │
           │   Database   │
           └─────────────┘
```

---

## Detailed Flow

The steps below assume the default `TRANSCRIPTION_SOURCE=captions`. With `audio`, transcription comes from browser audio capture and faster-whisper instead.

### 1. Transcription (always running)

```
Person speaks in meeting
        │
        ▼
Zoom renders live captions in DOM
        │
        ▼
Injected JS MutationObserver detects text change
        │
        ▼
console.log("CAPTION: [{speaker, text, time}]")
        │
        ▼
Python console handler (caption.py) parses JSON
        │
        ├── Is speaker the bot itself? ──► YES ──► Skip (avoid echo loop)
        │
        ▼ NO
Push (speaker, text) into transcript_queue
        │
        ▼
manager._persist_transcripts() drains queue
        │
        ├── 1. find_new_text(): extract only NEW words
        │      (Zoom captions grow incrementally like a typewriter)
        │
        ├── 2. Same speaker within 5 seconds? ──► Merge into existing DB row
        │
        ├── 3. Otherwise ──► Insert new DB row
        │
        └── 4. Pass text to ChatReplyEngine.on_voice_mention()
                        │
                        ▼
                  Does text mention the bot?
                  (regex: @ZBot, "hey bot", etc.)
                        │
                   NO ──┘  (stop here — silent transcription only)
                        │
                       YES ──► Continue to Step 2 below
```

### 2. AI Reply (only when @mentioned)

```
Bot is @mentioned (by voice or chat)
        │
        ├── Is it a "summarize" request? ──► YES ──► Go to Step 3
        │
        ▼ NO (regular question/task)
        │
        ├─── IMMEDIATELY (concurrent) ─────────────────────┐
        │                                                   │
        ▼                                                   ▼
  Pick contextual ack phrase               Start debounce timer (CHAT_REPLY_DEBOUNCE_MS, default 400)
  ("Hmm...", "On it!", etc.)               (resets if more input arrives)
        │                                                   │
        ▼                                                   ▼
  Generate ack audio (Kyutai TTS)          Timer fires → call the configured LLM
        │                                   │
        ▼                                   ├── System prompt (conversational engineer)
  Inject into WebRTC stream                 ├── Last 15 chat messages (context buffer)
        │                                   ├── Recent transcript lines from DB (LLM_TRANSCRIPT_CONTEXT_LINES, default 40)
        ▼                                   └── User's question
  ┌──────────────┐                                  │
  │ Bot SPEAKS   │                                  ▼
  │ "Hmm..."     │                          LLM returns reply (1-2 sentences)
  └──────────────┘                                  │
                                         ┌──────────┴──────────┐
                                         │                     │
                                         ▼                     ▼
                                  Send reply to          Generate reply audio
                                  Zoom chat (text)       (Kyutai TTS)
                                                               │
                                                               ▼
                                                        Inject into WebRTC
                                                               │
                                                               ▼
                                                        ┌──────────────┐
                                                        │ Bot SPEAKS   │
                                                        │ the reply    │
                                                        └──────────────┘
```

### 3. Summarize (special path)

```
"@ZBot summarize the meeting"
        │
        ▼
  Speak ack: "Summarizing now..."
  (pre-warmed cache → ~0ms)
        │
        ▼
  Fetch ALL transcript rows from SQLite
        │
        ▼
  Call the configured LLM
  (summarizer prompt, 600 token max)
        │
        ▼
  Send full summary to Zoom chat
        │
        ▼
  Speak: "Summary's in the chat!"
```

---

## WebRTC Audio Injection (how the bot "speaks")

```
At browser launch (before Zoom JS loads):

  navigator.mediaDevices.getUserMedia is INTERCEPTED
        │
        ▼
  When Zoom asks for microphone access:
  → Instead of real mic, receives a fake MediaStream
  → This stream is controlled by window.__zbotAudioDest
  → Between injections, stream emits silence

When bot needs to speak:

  Python: generate_audio_b64(text)
        │
        ▼
  Kyutai TTS generates WAV (24kHz mono) via its daemon or a subprocess
        │
        ▼
  WAV → base64 string
        │
        ▼
  Python calls page.evaluate("__zbotInjectAudio(b64)")
        │
        ▼
  Browser JS:
    atob(base64) → ArrayBuffer → AudioContext.decodeAudioData()
        │
        ▼
    AudioBufferSource → connects to __zbotAudioDest
        │
        ▼
    Zoom receives audio through its "microphone" track
        │
        ▼
    Other participants hear the bot speak
```

---

## Chat Message Detection

```
Person types in Zoom chat
        │
        ▼
Injected JS MutationObserver on chat panel
        │
        ▼
console.log("CHATMSG: {sender, text}")
        │
        ▼
Python console handler (manager.py)
        │
        ▼
chat_engine.on_chat_message(sender, text)
        │
        ├── Bot mentioned? ──► NO ──► Buffer message for context only
        │
        ▼ YES
  Same as Step 2 above, EXCEPT:
  → No spoken ack (typed messages get silent processing)
  → LLM reply IS spoken aloud + sent to chat
```

---

## What Does NOT Trigger AI

| Event | What happens |
|---|---|
| Someone speaks normally | Transcribed → saved to DB → displayed in web UI. **No AI.** |
| Someone types in chat without mentioning bot | Buffered for context. **No AI.** |
| Bot's own captions appear | Skipped entirely (echo prevention). |
| Empty/duplicate text | Filtered by find_new_text() dedup. |
