"""
Streamlit Cloud entrypoint.

Main file setting: streamlit_app.py
Local: streamlit run streamlit_app.py
"""

from __future__ import annotations

from hlp.dashboard import run_dashboard

run_dashboard()
