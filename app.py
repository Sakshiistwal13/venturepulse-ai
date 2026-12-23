"""VenturePulse AI — Streamlit Entry Point.

Delegates rendering and ML inference to dashboard.py so the main entry point
stays minimal and easy to maintain.
"""

from dashboard import run_dashboard


if __name__ == "__main__":
    run_dashboard()
