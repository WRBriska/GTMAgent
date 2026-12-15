"""Entry point for the Go To Market agent's command line.

    python main.py                          # run the default sample lead
    python main.py --company "BrightWave Health" --contact "Dana Cole" --title "VP Ops"
    python main.py --batch examples/leads.csv
    python main.py --list                   # show the built-in sample accounts
    python main.py --help                   # every option

The implementation lives in :mod:`gtm_agent.cli`; after ``pip install -e .`` the same command
is available as ``gtm-agent``.
"""

from gtm_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
