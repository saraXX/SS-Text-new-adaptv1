"""Load the COVID and FIVES description banks."""

from pathlib import Path

DESCRIPTION_DIR = (
    Path(__file__).resolve().parent / "modeling" / "vlms" / "evaluation_descriptions"
)

PROPERTIES = {
    "COVID": (
        ("opacity_type", "density", "texture", "shape", "margins"),
        ("location", "laterality", "lung_zone", "focality", "extent"),
        ("lung_volume", "silhouette_sign", "air_bronchograms", "pleural_fluid", "cardiac_size"),
    ),
    "FIVES": (
        ("color", "shape", "margins", "texture", "size"),
        ("central_location", "anatomical_landmark", "sector", "focality", "extent"),
        ("venous_caliber", "hemorrhage", "neuroretinal_rim", "deposits", "pigmentation"),
    ),
}

FINDINGS = {
    "COVID": {
        "Normal": """
no visible airspace opacity | preserved lung field lucency | uniform pulmonary background texture | no rounded lung opacity | no indistinct opacity margins
clear peripheral lung fields | clear lungs on both sides | clear lower lung zones | no focal pulmonary abnormality | no visible pulmonary involvement
preserved overall lung volume | a sharp left heart border | no visible air bronchograms | no visible pleural fluid | normal cardiac silhouette size
""",
        "COVID": """
hazy pulmonary airspace opacity | faint increase in lung density | mottled pulmonary opacity texture | rounded pulmonary opacity | indistinct pulmonary opacity margins
peripheral pulmonary opacity | bilateral lung involvement | lower lung zone opacity | several separate opacity foci | broad pulmonary involvement
relatively preserved lung volume | partial obscuration of the diaphragm | air bronchograms within opacity | no accompanying pleural fluid | normal cardiac silhouette size
""",
        "Pneumonia": """
visible airspace consolidation | increased pulmonary radiographic density | heterogeneous airspace opacity texture | irregular pulmonary opacity contour | poorly delineated opacity margins
retrocardiac airspace opacity | unilateral pulmonary involvement | lower lung zone opacity | a discrete airspace focus | limited pulmonary involvement
mildly reduced lung volume | an obscured hemidiaphragm contour | air bronchograms within consolidation | a small pleural effusion | normal cardiac silhouette size
""",
        "Lung Opacity": """
nonspecific pulmonary airspace opacity | subtle increase in pulmonary density | coarse internal opacity texture | band shaped pulmonary opacity | a relatively sharp opacity margin
perihilar pulmonary opacity | right sided pulmonary opacity | basilar pulmonary opacity | one discrete opacity focus | a limited area of opacity
local pulmonary volume loss | blurring of a cardiac border | no visible air bronchograms | no accompanying pleural fluid | normal cardiac silhouette size
""",
    },
    "FIVES": {
        "normal": """
uniform reddish fundus coloration | a smooth optic disc contour | well defined optic disc margins | even retinal background texture | a small central optic cup
clear central macular region | no lesion beside the optic disc | no visible retinal quadrant abnormality | no discrete retinal lesion focus | no visible area of retinal involvement
uniform retinal venous caliber | no visible retinal hemorrhage | a preserved neuroretinal rim | no visible macular deposits | uniform macular pigmentation
""",
        "diabetic retinopathy": """
reddish retinal lesions | round punctate retinal lesions | clearly outlined retinal lesions | granular retinal lesion texture | tiny punctate retinal lesions
retinal lesions near the macula | lesions beside retinal vessels | inferior retinal quadrant lesions | multiple separate lesion foci | a limited area of retinal involvement
beaded retinal venous segments | dot retinal hemorrhages | a continuous neuroretinal rim | yellow retinal hard exudates | visible background retinal pigmentation
""",
        "glaucoma": """
a pale optic cup | a vertically elongated cup | a well defined cup border | diminished peripapillary nerve fiber striations | an enlarged optic cup
rim thinning at the optic disc | a defect beside the disc | inferior neuroretinal rim thinning | a focal rim notch | rim loss across several sectors
visible retinal venous caliber | a small optic disc hemorrhage | a thin neuroretinal rim | no visible macular deposits | peripapillary pigment change
""",
        "age related macular degeneration": """
pale yellow macular deposits | rounded macular deposits | indistinct macular deposit margins | mottled macular background texture | macular deposits of varying sizes
deposits near the fovea | deposits within the macula | temporal macular sector deposits | several discrete deposit foci | a limited macular area of involvement
preserved retinal venous caliber | a macular hemorrhage | a continuous neuroretinal rim | visible macular drusen | focal macular pigment change
""",
    },
}


def candidate_bank(task, classes):
    image = "radiograph" if task == "COVID" else "fundus photograph"

    def phrases(finding):
        return [
            f"{finding.capitalize()}.",
            f"The {image} shows {finding}.",
            f"Visible finding: {finding}.",
            f"Imaging demonstrates {finding}.",
            f"The visible features include {finding}.",
            f"{finding.capitalize()} on the {image}.",
            f"The appearance shows {finding}.",
            f"On review of the image: {finding}.",
        ]

    bank = {}
    for name in classes:
        blocks = [
            line.split("|")
            for line in FINDINGS[task][name].strip().splitlines()
        ]
        if len(blocks) != 3 or any(len(block) != 5 for block in blocks):
            raise ValueError(f"Expected three blocks of five properties for {name}")
        bank[name] = [
            [phrases(finding.strip()) for finding in block]
            for block in blocks
        ]
    return bank


def load_candidate_bank(task, classes):
    path = DESCRIPTION_DIR / f"{task.lower()}_descriptions.txt"
    sections = {}
    name = None

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1]
            if name in sections:
                raise ValueError(f"Repeated class in {path}: {name}")
            sections[name] = {}
            continue

        prop, values = line.split(": ", 1)
        if name is None or prop in sections[name]:
            raise ValueError(f"Invalid property row in {path}: {line}")
        candidates = [value.strip() for value in values.split(" | ")]
        if not all(candidates):
            raise ValueError(f"Empty description in {path}: {name}/{prop}")
        candidates = [
            s if s.endswith((".", "?", "!")) else s + "." for s in candidates
        ]
        if len(candidates) < 5 or len(set(candidates)) != len(candidates):
            raise ValueError(f"{name}/{prop} needs five or more distinct descriptions.")
        sections[name][prop] = candidates

    if set(sections) != set(classes):
        raise ValueError(f"Expected these classes in {path}: {classes}")

    expected = {p for block in PROPERTIES[task] for p in block}
    for name, rows in sections.items():
        if set(rows) != expected:
            raise ValueError(f"Expected these properties for {name}: {sorted(expected)}")

    return {
        name: [[sections[name][p] for p in block] for block in PROPERTIES[task]]
        for name in classes
    }
