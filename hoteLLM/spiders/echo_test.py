import datetime as dt
import scrapy
from hoteLLM.items import HotelItem

class EchoSpider(scrapy.Spider):
    name = "echo_test"
    def start_requests(self):
        yield scrapy.Request("https://example.com", callback=self.parse)
    def parse(self, response):
        yield HotelItem(
            hotel_name="TEST HOTEL",
            province="TEST",
            district="TEST",
            certificate_type="TEST",
            source_url="https://example.com",
            last_seen=dt.datetime.utcnow().isoformat(),
            extras={}
        )
