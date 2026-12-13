
from pathlib import Path
import fitz

SOURCE = Path(
    "data/raw/dutch/Werkbestek_-_Contractdocumenten_gebundeld.pdf"
)

OUTPUT = Path("data/raw/dutch/split")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Start page and end page are inclusive.
sections = [
    ("01_basisovereenkomst", 1, 12),
    ("02_vraagspecificatie_algemeen", 13, 23),
    ("03_annexen_vraagspecificatie", 24, 47),
    ("04_technische_bijsluiter", 48, 67),
    ("05_vraagspecificatie_eisen", 68, 85),
    ("06_vraagspecificatie_proces", 86, 138),
    ("07_veiligheidsplan", 139, 158),
    ("08_vg_overdracht", 159, 159),
    ("09_risicolijst", 160, 161),
]

doc = fitz.open(SOURCE)

for name, start, end in sections:
    output_doc = fitz.open()
    output_doc.insert_pdf(doc, from_page=start - 1, to_page=end - 1)

    output_path = OUTPUT / f"{name}.pdf"
    output_doc.save(output_path)

    print(f"Created: {output_path} ({end - start + 1} pages)")

    output_doc.close()

doc.close()
print("Splitting complete.")
