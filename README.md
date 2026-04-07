# Book Companion

Book study app built with Streamlit.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python launch.py
```

## Why `python launch.py`?

This launcher calls `python -m streamlit run ...` so it works even when the
`streamlit` shell command is not on your `PATH`.
