import os
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    page = p.chromium.launch().new_page()
    page.goto(os.environ["APP_URL"], timeout=120000)
    page.wait_for_timeout(15000)
    button = page.get_by_role("button", name="get this app back up")
    if button.count():
        button.click()
        print("App was asleep, woke it")
        page.wait_for_timeout(90000)
    else:
        print("App is awake")
    page.wait_for_timeout(15000)
