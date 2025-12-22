from pathlib import Path
from urllib.parse import unquote

FOLDER = Path(r"C:\Users\user\dev\hoteLLM\tripadvisor_hotels\detailed_hotels")

def filename_to_hotel_name(stem: str) -> str:
    # Örn: "673596_Sevgi_Hotel_Kalkan" -> "Sevgi Hotel Kalkan"
    stem = unquote(stem)  # varsa %20 gibi URL-encoding'i çözer
    parts = stem.split("_")
    # baştaki ID (tamamen sayıysa) at
    if parts and parts[0].isdigit():
        parts = parts[1:]
    name = " ".join(p for p in parts if p)
    return name.strip()

json_files = sorted(FOLDER.glob("*.json"))
hotels = [filename_to_hotel_name(p.stem) for p in json_files]

# ekrana liste
for i, h in enumerate(hotels, 1):
    print(f"{i}. {h}")

# txt kaydet
out_txt = FOLDER / r"C:\Users\user\dev\hoteLLM\otellm\hotel_list.txt"
out_txt.write_text("\n".join(hotels), encoding="utf-8")

# csv kaydet (opsiyonel)
out_csv = FOLDER / r"C:\Users\user\dev\hoteLLM\otellm\hotel_list.csv"
out_csv.write_text("index,hotel_name\n" + "\n".join(f"{i},{h}" for i, h in enumerate(hotels, 1)), encoding="utf-8")

print(f"\nKaydedildi:\n- {out_txt}\n- {out_csv}")
