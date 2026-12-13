from pathlib import Path
from ris_edge.extract_crops import make_contact_sheet

crops = sorted(Path("data/cleaning/sample/clean").glob("*.jpg"))
print(f"{len(crops)} crops: {[p.name for p in crops]}")
make_contact_sheet(crops, Path("data/out/contact.jpg"))
print("Done")
