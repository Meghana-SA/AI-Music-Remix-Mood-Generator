# AI Remix Studio

Streamlit app to analyze uploaded audio, detect mood, generate remix audio, and download output.

## Local Run

1. Create and activate venv

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

2. Install dependencies

```powershell
pip install -r requirements.txt
```

3. Add environment variable in `.env`

```env
HF_TOKEN=your_huggingface_token_here
```

4. Run app

```powershell
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)

1. Push this project to a GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **New app** and select:
   - Repo: your repository
   - Branch: main
   - Main file path: `app.py`
4. Open **Advanced settings** -> **Secrets** and add:

```toml
HF_TOKEN = "your_huggingface_token_here"
```

5. Click **Deploy**.

After deployment, anyone with the app URL can upload audio, generate a remix, play it, and download it.

## Notes

- If cloud generation fails or HF token is missing, app falls back to local remix generation.
- Do not commit `.env` with real tokens.
