# Live deployment

The live app has two parts:

| Part | Where | Why |
| --- | --- | --- |
| Web app (React) | Vercel | static site, free |
| Backend (voice, agent, database) | Hugging Face Space | needs 2 GB or more of memory for the voice models; Vercel cannot run it |

The web app calls the backend directly. The deployed database starts empty except for the doctor account
(`doctor` / `demo`).

## 1. Make the GitHub repository public
GitHub, repository Settings, Danger Zone, Change visibility, Public. The hackathon rules need this, and the Space builds
the backend from the public repository.

## 2. Backend on a Hugging Face Space
1. huggingface.co, New Space. Name: `aiera-care`. SDK: **Docker**, template **Blank**, hardware **CPU basic (free)**, Public.
2. In the new Space open **Files**, **Add file**, **Upload files**, and upload the two files from
   `deploy/huggingface/` in this repository: `Dockerfile` and `README.md`. Commit.
3. Wait for the build (about 10 to 15 minutes the first time, it downloads the voice models).
4. Open `https://<your-hf-username>-aiera-care.hf.space/api/health`. It should show `"status": "ok"`.
5. Optional: Space Settings, Variables and secrets, add `GROQ_API_KEY_1` (secret) for full language-model replies.

## 3. Web app on Vercel
From `frontend/`, with your backend address:

```bash
vercel link --yes --project aiera-care
vercel env add VITE_API_URL production        # value: https://<your-hf-username>-aiera-care.hf.space
vercel deploy --prod --yes
```

The app is then live at `https://aiera-care.vercel.app`. (Vercel addresses end in `.vercel.app`; a dotted name such as
`aiera.care.vercel.com` is not possible.)

If you use a different Vercel address, also set `AIERA_CORS_ORIGINS` on the Space to that address.

## Notes
- A free Space sleeps after a period of no use and wakes on the next request (about a minute). Open the health URL
  before recording or demoing.
- The Space's database is not persistent: a restart returns it to the empty state.
- Voice on free CPU hardware is slower than on a laptop, since Kokoro runs on shared CPU.
