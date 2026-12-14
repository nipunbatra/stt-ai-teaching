# Streamlit Community Cloud

Use the files in `lecture-demos/week09/ai-apps-tutorial/`. Run local commands from that directory.

## Files to keep

- `app.py`
- `v10.py`
- `requirements.txt`
- `.streamlit/config.toml`

## Local check before deploying

```bash
streamlit run app.py
```

## Deploy steps

1. Push this repository to GitHub.
2. Open Streamlit Community Cloud.
3. Click `Create app`.
4. Choose the repository, branch, and file path `lecture-demos/week09/ai-apps-tutorial/app.py`. If you copied the tutorial to its own repository, use `app.py`.
5. Deploy.

## Teaching note

Community Cloud is the easiest first deployment because students only need a GitHub repo plus an entrypoint file.
