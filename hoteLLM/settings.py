# @'
BOT_NAME = "hoteLLM"
SPIDER_MODULES = ["hoteLLM.spiders"]
NEWSPIDER_MODULE = "hoteLLM.spiders"

ROBOTSTXT_OBEY = True
CONCURRENT_REQUESTS = 8
DOWNLOAD_DELAY = 0.5
DEFAULT_REQUEST_HEADERS = {
    "User-Agent": "hoteLLM-scraper/0.1 (+noncommercial research)"
}

# Playwright + asyncio reactor
TWISTED_REACTOR = "twisted.internet.asyncioreactor.AsyncioSelectorReactor"
DOWNLOAD_HANDLERS = {
    "http": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
    "https": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
}
PLAYWRIGHT_BROWSER_TYPE = "chromium"
PLAYWRIGHT_DEFAULT_NAVIGATION_TIMEOUT = 60_000
PLAYWRIGHT_LAUNCH_OPTIONS = {"headless": True}

ITEM_PIPELINES = {
    "hoteLLM.pipelines.JsonlWriter": 100,
    "hoteLLM.pipelines.DuckDBWriter": 200,
}

LOG_LEVEL = "INFO"
# '@ | Set-Content -Encoding UTF8 .\hoteLLM\settings.py
