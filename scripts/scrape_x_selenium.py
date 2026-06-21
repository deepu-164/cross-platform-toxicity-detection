#!/usr/bin/env python3
"""
scrape_x_selenium.py
Unicode-safe Twitter/X reply scraper using Selenium.
Attaches to an existing Chrome session (logged-in profile).
"""

import sys

# ------------------ FORCE UTF-8 OUTPUT (WINDOWS SAFE) ------------------
try:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import time
import json
import argparse
import hashlib
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC


# ------------------ utils ------------------
def tweet_id_from_url(url: str) -> str:
    return url.rstrip("/").split("/")[-1]


def ensure_out_dir() -> Path:
    d = Path("data/scraped")
    d.mkdir(parents=True, exist_ok=True)
    return d


def h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ------------------ driver ------------------
def build_driver_attach(debugger_address: str):
    """
    Attach to an already running Chrome instance
    (NOT guest mode, NOT a new profile).
    """
    opts = Options()
    opts.debugger_address = debugger_address

    service = Service()
    driver = webdriver.Chrome(service=service, options=opts)
    driver.set_page_load_timeout(60)

    print(f"[INFO] Attached to Chrome debugger at {debugger_address}")
    return driver


# ------------------ scraper ------------------
def scrape_replies(driver, url: str, max_replies: int):
    driver.get(url)
    time.sleep(4)

    # Wait for primary column (CRITICAL)
    primary = WebDriverWait(driver, 20).until(
        EC.presence_of_element_located(
            (By.XPATH, "//div[@data-testid='primaryColumn']")
        )
    )
    print("[INFO] Primary column found")

    collected = []
    seen = set()

    scroll_rounds = 0
    while len(collected) < max_replies and scroll_rounds < 60:
        scroll_rounds += 1

        # Only tweet text inside primary column
        text_nodes = primary.find_elements(
            By.XPATH, ".//div[@data-testid='tweetText']"
        )
        print(f"[DEBUG] visible tweetText blocks = {len(text_nodes)}")

        for t in text_nodes:
            try:
                text = t.text.strip()
                if not text or len(text) < 10:
                    continue

                # Find nearest article (tweet container)
                article = t.find_element(By.XPATH, "ancestor::article")

                # Extract username
                handle = "unknown"
                try:
                    a = article.find_element(
                        By.XPATH, ".//a[starts-with(@href,'/')]"
                    )
                    handle = a.get_attribute("href").rstrip("/").split("/")[-1]
                except Exception:
                    pass

                key = h(handle + text)
                if key in seen:
                    continue

                seen.add(key)
                collected.append({
                    "author_handle": handle,
                    "reply_text": text
                })

            except Exception:
                continue

        print(f"[SCRAPER] collected = {len(collected)}")

        # Scroll PRIMARY column only
        driver.execute_script(
            "arguments[0].scrollTop = arguments[0].scrollHeight",
            primary
        )
        time.sleep(1.6)

    return collected


# ------------------ main ------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--max_replies", type=int, default=200)
    ap.add_argument("--attach_debugger", action="store_true")
    ap.add_argument("--debugger_address", default="127.0.0.1:9222")
    args = ap.parse_args()

    driver = build_driver_attach(args.debugger_address)

    try:
        replies = scrape_replies(driver, args.url, args.max_replies)
    finally:
        driver.quit()

    # ------------------ NEW FIX (IMPORTANT) ------------------
    if not replies:
        print(
            "[WARN] No replies scraped. "
            "Replies may be hidden, restricted, or unavailable."
        )

    out = ensure_out_dir() / f"{tweet_id_from_url(args.url)}_replies.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(replies, f, ensure_ascii=False, indent=2)

    print(f"[OUT] Saved {len(replies)} replies to {out}")
