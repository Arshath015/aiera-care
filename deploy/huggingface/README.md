---
title: Aiera Care API
emoji: 🩺
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Aiera Care API

Backend for [Aiera Care](https://github.com/Arshath015/aiera-care): the FastAPI service with local Whisper speech
recognition and Kokoro voice. The web app is served separately.

Health check: `/api/health`

Optional Space secrets (Settings, Variables and secrets): `GROQ_API_KEY_1` for full language-model replies, and
`AIERA_SECRET` to sign login tokens. The app runs without either.
