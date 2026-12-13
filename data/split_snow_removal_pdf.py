
from pathlib import Path
import fitz

SOURCE = Path(
    "data/raw/dutch/Vastgesteld bestek met zaakID 31066490 VRW.pdf"
)

OUTPUT = Path("data/raw/dutch/split_31066490")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Page numbers below are 1-based and inclusive.
sections = [
    ("01_tender_procedure", 4, 9),
    ("02_service_specification", 10, 19),
    ("03_general_conditions", 20, 31),
    ("04_equipment_list", 32, 32),
    ("05_truck_requirements", 33, 37),
    ("06_deicing_guidelines", 38, 41),
    ("07_safety_and_route_overviews", 42, 44),
    ("08_chemical_requirements", 45, 46),
    ("09_salt_bin_overview", 47, 47),
]

source = fitz.open(SOURCE)

for name, start_page, end_page in sections:
    output = fitz.open()
    output.insert_pdf(
        source,
        from_page=start_page - 1,
        to_page=end_page - 1,
    )

    output_path = OUTPUT / f"{name}.pdf"
    output.save(output_path)
    output.close()

    print(f"Created: {output_path}")

source.close()

print("\nSplitting complete.")
