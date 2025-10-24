# @'
import json, duckdb
from pathlib import Path
from itemadapter import ItemAdapter

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

class JsonlWriter:
    def open_spider(self, spider):
        self.f = open(DATA_DIR / "ktb_hotels.jsonl", "a", encoding="utf-8")
    def close_spider(self, spider):
        self.f.close()
    def process_item(self, item, spider):
        self.f.write(json.dumps(ItemAdapter(item).asdict(), ensure_ascii=False) + "\n")
        return item

class DuckDBWriter:
    def open_spider(self, spider):
        self.db = duckdb.connect(str(DATA_DIR / "hotels.duckdb"))
        self.db.execute("""
        CREATE TABLE IF NOT EXISTS hotels (
            hotel_name TEXT,
            province TEXT,
            district TEXT,
            certificate_type TEXT,
            source_url TEXT,
            last_seen TIMESTAMP,
            extras MAP(VARCHAR, VARCHAR)
        );
        """)
    def close_spider(self, spider):
        self.db.close()
    def process_item(self, item, spider):
        a = ItemAdapter(item).asdict()
        self.db.execute("""
            INSERT INTO hotels VALUES (?, ?, ?, ?, ?, ?, ?)
        """, [a["hotel_name"], a["province"], a["district"], a["certificate_type"],
              a["source_url"], a["last_seen"], a["extras"]])
        return item
# '@ | Set-Content -Encoding UTF8 .\hoteLLM\pipelines.py
