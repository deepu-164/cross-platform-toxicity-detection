from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

SCRAPER = PROJECT_ROOT / "scripts" / "scrape_x_selenium.py"
ANALYZER = PROJECT_ROOT / "scripts" / "analyze_scraped_toxicity.py"


def run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def main(tweet_url: str, max_replies: int = 200):
    if not tweet_url.startswith("http"):
        raise ValueError("Invalid Twitter/X URL")

    run([
        PYTHON,
        str(SCRAPER),
        "--url", tweet_url,
        "--max_replies", str(max_replies),
        "--attach_debugger"
    ])

    run([
        PYTHON,
        str(ANALYZER)
    ])
