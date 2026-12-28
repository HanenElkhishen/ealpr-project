"""EALPR Streamlit entry point: Read Plate, History, Dashboard & How It Works."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import streamlit as st

from ealpr.ui import dashboard, history, read_plate

st.set_page_config(page_title="EALPR — Egyptian License Plate Recognition", layout="wide")

navigation = st.navigation(
    [
        st.Page(read_plate.render, title="Read Plate", url_path="read-plate", default=True),
        st.Page(history.render, title="History", url_path="history"),
        st.Page(dashboard.render, title="Dashboard & How It Works", url_path="dashboard"),
    ]
)
navigation.run()
