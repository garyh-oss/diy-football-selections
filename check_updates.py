import json
import os
from pathlib import Path
import requests

NTFY_TOPIC = os.environ["NTFY_TOPIC"]
APP_URL = "https://diy-football-selections-git-752370378986.europe-west1.run.app"  # Replace with your Streamlit URL

FEEDS = {
    "Upcoming Fixtures & Odds": "https://www.football-data.co.uk/fixtures.csv",
    "2026/27 Results & Shot Stats": "https://www.football-data.co.uk/mmz4281/2627/E0.csv",
}

STATE_FILE = Path("feed_state.json")
HEADERS = {"User-Agent": "Mozilla/5.0"}


def get_remote_stamp(url):
    r = requests.head(url, headers=HEADERS, timeout=15, allow_redirects=True)
    if r.status_code >= 400 or "Last-Modified" not in r.headers:
        r = requests.get(url, headers=HEADERS, timeout=15, stream=True)
        r.close()
    return r.headers.get("Last-Modified") or r.headers.get("ETag") or r.headers.get("Content-Length")


def notify(title, message):
    requests.post(
        f"https://ntfy.sh/{NTFY_TOPIC}",
        data=message.encode("utf-8"),
        headers={
            "Title": title,
            "Click": APP_URL,
            "Tags": "soccer,bell",
        },
        timeout=15,
    )


def main():
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    changed = False

    for label, url in FEEDS.items():
        stamp = get_remote_stamp(url)
        if not stamp:
            continue
        if state.get(label) != stamp:
            # Avoid alerting on the very first baseline run
            if label in state:
                notify(
                    f"Feed Updated: {label}",
                    f"New data detected ({stamp}). Tap to open your selections app.",
                )
            state[label] = stamp
            changed = True

    if changed:
        STATE_FILE.write_text(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
