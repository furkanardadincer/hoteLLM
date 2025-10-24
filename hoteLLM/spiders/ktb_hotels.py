import os, re, datetime as dt
import scrapy
from scrapy_playwright.page import PageMethod
from selectolax.parser import HTMLParser
from hoteLLM.items import HotelItem

class KtbHotelsSpider(scrapy.Spider):
    name = "ktb_hotels"
    custom_settings = {"CONCURRENT_REQUESTS": 2, "DOWNLOAD_DELAY": 1.0}

    start_urls = [
        # 4 = Turizm İşletme Belgesi, 5 = Basit Konaklama
        "https://ktb.gov.tr/genel/searchhotel.aspx?certificateType=4&lang=tr",
        "https://ktb.gov.tr/genel/searchhotel.aspx?certificateType=5&lang=tr",
    ]

    def start_requests(self):
        for url in self.start_urls:
            tag = "isletme" if "certificateType=4" in url else "basit"
            out_html = f"data/debug/ktb_{tag}.html"
            out_png  = f"data/debug/ktb_{tag}.png"

            yield scrapy.Request(
                url,
                meta={
                    "playwright": True,
                    "playwright_page_methods": [
                        PageMethod("wait_for_load_state", "domcontentloaded"),
                        PageMethod("wait_for_selector", "text=Sertifikalı Konaklama Tesisleri", timeout=60000),

                        # 1) "ARA" butonuna tıkla (farklı yazımlar için dene)
                        PageMethod("click", "button:has-text('Ara')", timeout=2000),
                        PageMethod("click", "text=ARA", timeout=2000),
                        PageMethod("evaluate", """
                            () => {
                              const candidates = [...document.querySelectorAll('button, a, input[type=button], input[type=submit]')];
                              const el = candidates.find(e => (e.innerText||e.value||'').trim().toLowerCase() === 'ara');
                              if (el) el.click();
                            }
                        """),
                        # 2) Sonuçların yüklenmesini bekle
                        PageMethod("wait_for_load_state", "networkidle"),
                        PageMethod("wait_for_timeout", 2500),

                        # 3) Ekran görüntüsü + HTML dök (debug için altın değerinde)
                        PageMethod("evaluate", "window.scrollTo(0, document.body.scrollHeight)"),
                        PageMethod("screenshot", path=out_png, full_page=True),
                    ],
                    # Parser'a hangi dosyaya yazacağımızı söyleyelim
                    "debug_out": {"html": out_html, "png": out_png},
                },
                callback=self.parse_results,
            )

    def parse_results(self, response):
        cert_type = "Turizm İşletme Belgesi" if "certificateType=4" in response.url else "Basit Konaklama"

        # Debug: render sonrası HTML'i kaydet
        os.makedirs("data/debug", exist_ok=True)
        out_html = response.meta.get("debug_out", {}).get("html")
        if out_html and not os.path.exists(out_html):
            with open(out_html, "w", encoding="utf-8") as f:
                f.write(response.text)

        # Tüm metni tek string yapıp regex ile yakala
        tree = HTMLParser(response.text)
        text = (tree.body.text(separator="\n", strip=True) if tree.body else tree.text(separator="\n", strip=True))

        # KTB sonuçlarında tipik satır: "10 KARAKÖY İSTANBUL · : İSTANBUL / BEYOĞLU · - / 09.10.2025"
        # Ayrıca bazen "İl / İlçe:" alt yazıları görünüyor; o yüzden adı ve "İl / İlçe" kısımlarını esnek yakalayalım.
        pattern = re.compile(
            r"(?P<name>[^\n·:]+?)\s+[·:\-]\s*:?\s*(?P<prov>[A-Za-zÇĞİÖŞÜçğıöşüİ ]+)\s*/\s*(?P<dist>[A-Za-zÇĞİÖŞÜçğıöşüİ \-]+)",
            re.MULTILINE
        )

        now = dt.datetime.utcnow().isoformat()
        seen = set()
        count = 0

        for m in pattern.finditer(text):
            hotel = m.group("name").strip(" -·:\n\r\t")
            prov  = m.group("prov").title().strip()
            dist  = m.group("dist").title().strip()
            if not hotel or not prov or not dist:
                continue

            key = (hotel.lower(), prov.lower(), dist.lower(), cert_type)
            if key in seen:
                continue
            seen.add(key)

            yield HotelItem(
                hotel_name=hotel,
                province=prov,
                district=dist,
                certificate_type=cert_type,
                source_url=response.url,
                last_seen=now,
                extras={},
            )
            count += 1

        self.logger.info("Parsed %d items from %s", count, response.url)
