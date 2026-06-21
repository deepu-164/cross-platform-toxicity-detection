from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

SCRAPER = PROJECT_ROOT / "scripts" / "scrape_x_selenium.py"
ANALYZER = PROJECT_ROOT / "scripts" / "analyze_scraped_toxicity.py"
OUTPUT_JSON = PROJECT_ROOT / "data" / "reports" / "twitter_live_leaderboard.json"


def run_twitter_live(tweet_url: str, max_replies: int = 200):
    if not tweet_url.startswith("http"):
        raise ValueError("Invalid Twitter/X URL")

    scrape = subprocess.run(
        [PYTHON, SCRAPER, "--url", tweet_url, "--max_replies", str(max_replies)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if scrape.returncode != 0:
        raise RuntimeError(scrape.stderr)

    analyze = subprocess.run(
        [PYTHON, ANALYZER],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if analyze.returncode != 0:
        raise RuntimeError(analyze.stderr)

    if not OUTPUT_JSON.exists():
        raise FileNotFoundError("Leaderboard JSON not generated")

    return OUTPUT_JSON
