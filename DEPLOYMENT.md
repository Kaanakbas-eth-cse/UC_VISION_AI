# Deploying the web interface (invite-only)

The interface is hosted as a **private app on Streamlit Community Cloud**: only people whose e-mail address has been invited can open it, from any browser (Safari, Chrome, phone or desktop). Sign-in is handled by Streamlit (Google account, or a single-use link sent by e-mail), so the app contains no password handling of its own.

The model weights (~420 MB) are too large for GitHub. They live in a **private Hugging Face model repository** and are downloaded by the app at start-up with a read-only token.

```
browser (invited user) ──HTTPS──> Streamlit Community Cloud (private app)
                                      │  code: private GitHub repository
                                      └─ weights: private Hugging Face repository (read-only token)
```

## What protects the app

| Measure | How |
|---|---|
| Access by invitation only | Private Streamlit app; viewers are invited by e-mail and must sign in |
| Encrypted traffic | HTTPS, provided by Streamlit Community Cloud |
| Private source code | The GitHub repository stays private |
| Private weights | Private Hugging Face repository; the app uses a read-only token stored as a secret |
| No image storage | Images are analysed in memory; results are cached per session only and discarded when it ends |
| Abuse limits | 25 MB per file, 60 images per analysis |
| Research-use notice | Every session starts with an acknowledgement: research prototype, not a medical device, de-identified images only |
| Not indexed | Private apps are not reachable by search engines |

No system is perfectly secure. Images are processed on Streamlit's cloud servers, so **only de-identified images or images from public research datasets should be uploaded**. Real patient data would require a data-protection assessment (Swiss nFADP / GDPR) and hosting approved by the institution.

## Step 1: upload the weights to a private Hugging Face repository

1. Create an account on <https://huggingface.co>.
2. Create a **write** access token: *Settings → Access Tokens → Create new token*.
3. Sign in from the project folder (the command asks for the token; it is stored by Hugging Face's tool, not in the project):
   ```powershell
   .venv\Scripts\hf.exe auth login
   ```
4. Upload the six checkpoints (replace `<username>`):
   ```powershell
   .venv\Scripts\python.exe scripts/upload_weights.py <username>/ucvision-weights
   ```
   The script creates the repository as **private** and refuses to upload to a public one.
5. Create a second, **read-only** token for the app: *Access Tokens → Create new token → Fine-grained*, with read access to `<username>/ucvision-weights` only.

## Step 2: create the app on Streamlit Community Cloud

1. Go to <https://share.streamlit.io> and sign in with GitHub. Allow access to private repositories when asked.
2. *Create app → Deploy a public app from GitHub* (the app becomes private automatically because the repository is private):
   - Repository: `Kaanakbas-eth-cse/UC_VISION_AI`
   - Branch: `main`
   - Main file path: `app/app.py`
   - App URL: choose a subdomain, e.g. `ucvision`
3. *Advanced settings*:
   - Python version: **3.11**
   - Secrets:
     ```toml
     HF_MODEL_REPO = "<username>/ucvision-weights"
     HF_TOKEN = "<read-only token from step 1.5>"
     ```
4. *Deploy*. The first build installs PyTorch (CPU) from `app/requirements.txt` and takes a few minutes; the first visit then downloads the weights (about 1 minute).

## Step 3: invite people

*App settings → Sharing → "Only specific people can view this app"*, then enter each e-mail address and click *Invite*. Each invitee receives a link; they sign in with Google if their address is a Google account, otherwise with a single-use e-mail link. Invitees cannot invite others. Access can be revoked at any time from the same screen.

## Operating notes

- **Updates:** every push to `main` redeploys the app automatically.
- **Sleep:** an app with no traffic for 12 hours hibernates; the next visitor wakes it up (about a minute).
- **Resources:** about 2.7 GB of memory and up to 2 CPU cores (Streamlit's figures, may change). The 6-model ensemble fits but takes roughly 10–30 s per image; the *Fast* mode uses a single model.
- **One private app** per Streamlit workspace.
- **Rotating the token:** create a new read-only token on Hugging Face, paste it into *App settings → Secrets*, then delete the old one.
- **Secrets stay out of git:** `.streamlit/secrets.toml` and `app/.streamlit/secrets.toml` are listed in `.gitignore`.

## Running locally

Nothing changes locally: with the `.pth` files in `models/`, the app uses them directly and downloads nothing.

```powershell
cd UC_Vision_AI
.\.venv\Scripts\streamlit.exe run app/app.py
```
