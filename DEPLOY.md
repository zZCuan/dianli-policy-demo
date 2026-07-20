# Streamlit Community Cloud deployment

## Files to upload to GitHub

Upload the application source, including:

- `app.py`, `config.py`, `schemas.py`, `graph.py`, `input_data.py`, `simulator.py`
- `pipeline/`, `llm/`, `prompts/`, `viz/`
- `omml2mml.xsl`
- `requirements.txt`
- `.streamlit/config.toml`
- `.streamlit/secrets.toml.example`
- `.gitignore`

Do not upload `abc/`, `__pycache__/`, `output/`, `.env`, or `.streamlit/secrets.toml`.

## Local environment variable

Linux / WSL, for the current terminal only:

```bash
export DEEPSEEK_API_KEY='your-new-key'
streamlit run app.py
```

Windows PowerShell, for the current terminal only:

```powershell
$env:DEEPSEEK_API_KEY='your-new-key'
streamlit run app.py
```

Alternatively, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and replace the placeholder locally.

## Streamlit Community Cloud

In the app deployment page, open **Advanced settings > Secrets** and paste:

```toml
DEEPSEEK_API_KEY = "your-new-key"
LLM_BASE_URL = "https://api.deepseek.com"
LLM_MODEL = "deepseek-chat"
```

Select `app.py` as the entrypoint. Do not add the real key to GitHub.
