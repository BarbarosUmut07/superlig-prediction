"""Visit the Streamlit app with a real browser so Community Cloud keeps it awake.

Community Cloud puts an app to sleep after 12 hours without visitors ("To keep
your app awake, simply visit your app", Streamlit docs). This script is that
visit. If the app is already asleep, it presses the wake-up button.

Usage: python .github/keep_awake.py [URL]
"""

import re
import sys

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "https://superlig-prediction.streamlit.app"
WAKE_BUTTON = re.compile("get this app back up", re.IGNORECASE)
APP_TITLE = "Süper Lig Predictor"


def find_in_frames(page, text):
    """Return the first visible element with `text` in the page or any of its frames."""
    for frame in page.frames:
        element = frame.get_by_text(text).first
        if element.count() and element.is_visible():
            return element
    return None


def main():
    """Open the app, wake it up if needed and wait until it is running."""
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page.goto(URL, timeout=120_000)
        # Wait up to 3 minutes for either the app itself or the sleeping page.
        for _ in range(36):
            page.wait_for_timeout(5_000)
            if find_in_frames(page, APP_TITLE):
                print(f"The app is awake: {URL}")
                break
            button = find_in_frames(page, WAKE_BUTTON)
            if button:
                print("The app was asleep; pressing the wake-up button")
                button.click()
        else:
            browser.close()
            sys.exit("The app did not load within 3 minutes")
        browser.close()


if __name__ == "__main__":
    main()
