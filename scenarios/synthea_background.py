"""Make a long synthetic background history for each scenario patient with Synthea.

The authored case record stays the source of the scenario facts. This script adds older,
unrelated history (laboratory results, vital signs, procedures, visits, resolved acute
conditions with their short medicine courses, vaccinations and smoking status) so that each
FHIR record has the size of a real longitudinal record. Synthea runs only the acute modules in
ACUTE_MODULES, so the background has no chronic disease and no long-term medicine that the
authored record does not show. chronic_history.py writes the history of the authored chronic
conditions. Each history covers the
YEARS_OF_HISTORY years that end GAP_DAYS before the baseline cognitive assessment. The record
holds dates without times, UK labels and UK units, as a UK GP record does. Visits fall on days that
the surgery is open. Vaccinations follow the NHS programme in England for the patient's age. They
continue after the history, up to GAP_DAYS before the story starts (vaccination_end).

Usage: poetry run python scenarios/synthea_background.py
The script writes scenarios/fixtures/background/<case>.json. build.py adds these resources
to the FHIR fixtures. Synthea (Apache-2.0) runs from data/synthea/synthea.jar
(synthea-with-dependencies.jar, build bd8a52b of 2026-10-21).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import zipfile
import zlib
from datetime import date, timedelta
from pathlib import Path

import yaml
from uk_calendar import gp_closed, open_day

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "scenarios"
OUT = SCENARIOS / "fixtures" / "background"
SYNTHEA_DIR = ROOT / "data" / "synthea"
JAVA = "/Library/Java/JavaVirtualMachines/zulu-17.jdk/Contents/Home/bin/java"

GAP_DAYS = 30
YEARS_OF_HISTORY = 20
BACKGROUND_SIZE = 1000
KEEP_TYPES = {"Observation", "Procedure", "Encounter", "Condition", "MedicationRequest", "Immunization"}
# Synthea modules that make only short, self-limiting illness and routine checks.
# Every other module is replaced by an empty module. The injuries module stays out: its falls,
# fractures and head injuries would compete with the scenario stories.
ACUTE_MODULES = {"wellness_encounters", "bronchitis", "sinusitis", "sore_throat", "ear_infections", "appendicitis"}
# The authored records hold these measures; background values would compete with them.
DROP_LOINC = {
    "29463-7", "39156-5", "85354-9", "8480-6", "8462-4", "8867-4",  # weight, BMI, BP, HR
    "33914-3", "62238-1", "98979-8", "72106-8", "72172-0",  # eGFR, MMSE, MoCA
    "2160-0", "38483-4", "6299-2", "3094-0",  # creatinine, urea nitrogen
    "2093-3", "18262-6", "2085-9", "2571-8",  # lipids: some authored records hold a statin
    # US wellness-visit routines that a UK GP does not record at each visit: a 0-10 pain score and a
    # respiratory rate. Platelet distribution width, mean platelet volume and RDW (Synthea codes RDW as a
    # percentage, 788-0, but gives it in fL). The full blood count ranges of University Hospitals Dorset,
    # Gloucestershire and Newcastle hospitals list none of them.
    "72514-3", "9279-1", "32207-3", "32623-1", "788-0",
}
DROP_OBSERVATION_CATEGORIES = {"survey"}
SMOKING_STATUS = "72166-2"  # the only social-history observation that is kept
# Topics that would change a scenario's clinical or social story.
DROP_TEXT = re.compile(
    r"alzheimer|dementia|cognit|donepezil|memantine|galantamine|rivastigmine|mmse|moca"
    r"|abuse|violence|overdose|opioid|drug|alcohol|substance|pregnan|miscarr|labor force"
    r"|employ|educat|housing|income|insurance|prison|refugee|isolation|stress|depress|anxiety"
    r"|hospice|palliative|terminal|death"
    r"|urin|electrocardio|dental|dentist|gingiv|tooth|teeth|skilled nursing|social care|fall scale"
    r"|codone|codeine|morphine|meperidine|pethidine|fentanyl|tramadol|tapentadol|buprenorphine|methadone"
    # Tests that Synthea does at acute sore throat and acute bronchitis visits, with no result. NICE NG84
    # 1.1.3 decides on an antibiotic from FeverPAIN or Centor criteria, and NG120 1.1 manages an acute
    # cough without tests unless a more serious illness is suspected.
    r"|throat culture|sputum examination|measurement of respiratory function",
    re.IGNORECASE,
)
SYNTHETIC_TAG = {
    "system": "https://triadcare.local/fhir/CodeSystem/data-classification",
    "code": "synthea-background",
}


# Synthea unit -> (UK unit, factor, decimals), by LOINC code. Other results keep their unit.
UK_UNITS = {
    "718-7": ("g/L", 10, 0), "786-4": ("g/L", 10, 0),  # haemoglobin, MCHC
    "4544-3": ("L/L", 0.01, 2),  # haematocrit
}
UK_COUNT_UNITS = {"10*3/uL": "10*9/L", "10*6/uL": "10*12/L"}
# Red cell indices by LOINC code. Synthea draws each value of a blood count on its own, but an
# analyser derives the indices from one sample: MCHC = Hb / Hct, MCV = Hct / RBC, MCH = Hb / RBC.
HAEMOGLOBIN, HAEMATOCRIT, RED_CELLS, MCV, MCH, MCHC = "718-7", "4544-3", "789-8", "787-2", "785-6", "786-4"
# Synthea draws haemoglobin from 120 to 175 g/L for both sexes. Each value moves linearly into the range for the sex
# at University Hospitals Dorset: 120 to 150 g/L for women and 130 to 170 g/L for men.
SYNTHEA_HAEMOGLOBIN = (120, 175)
UK_HAEMOGLOBIN = {"female": (120, 150), "male": (130, 170)}
# Synthea draws MCHC from 330 to 360 g/L, above the 315 to 345 g/L range at University Hospitals Dorset. The MCHC
# moves into that range, and also keeps MCH (MCV x MCHC) at 27 to 32 pg and haematocrit (Hb / MCHC) inside the range
# for the sex. These haematocrit limits are inside the ranges of Dorset, Gloucestershire and Newcastle hospitals.
SYNTHEA_MCHC = (330, 360)
UK_MCHC = (315, 345)
UK_MCH = (27, 32)
UK_HAEMATOCRIT = {"female": (0.37, 0.46), "male": (0.40, 0.50)}
# Synthea draws the white cell count from 3.5 to 10.5 and the platelet count from 150 to 450 (x 10^9/L). Each
# value moves linearly into the range at University Hospitals Dorset: 4.0 to 10.0 and 150 to 410.
WHITE_CELLS, PLATELETS = "6690-2", "777-3"
UK_COUNTS = {WHITE_CELLS: ((3.5, 10.5), (4.0, 10.0), 1), PLATELETS: ((150, 450), (150, 410), 0)}
# Synthea codes sinusitis as viral, bacterial or unspecified, and prescribes an antibiotic at 20% of
# visits, also for viral sinusitis. UK GPs prescribe an antibiotic at most sinusitis consultations
# (Pouwels 2018, https://doi.org/10.1093/jac/dkx502), and NICE NG79 1.1 manages acute sinusitis by how
# long the symptoms last, not by a viral or bacterial label. So every episode records "Acute
# sinusitis". Chronic sinusitis (40055000) is not acute and stays out.
SINUSITIS_CODES = {"444814009", "75498004", "36971009"}  # viral, acute bacterial, unspecified
ACUTE_SINUSITIS = "Acute sinusitis (disorder)"
# Synthea confirms streptococcal sore throat with a throat culture. A UK GP decides on an antibiotic
# from FeverPAIN or Centor criteria (NICE NG84 1.1.3), and NG84 1.1.1 names pharyngitis and tonsillitis
# as acute sore throat. So a sore throat with an antibiotic records acute tonsillitis, and one without
# an antibiotic records acute viral pharyngitis, like the other sore throats.
STREP_SORE_THROAT = "43878008"
TREATED_SORE_THROAT = "Acute tonsillitis (disorder)"
UNTREATED_SORE_THROAT = "Acute viral pharyngitis (disorder)"
SINUSITIS_PRODUCT = "Amoxicillin 250 MG / Clavulanate 125 MG Oral Tablet"
# NICE NG79 (https://www.nice.org.uk/guidance/ng79/chapter/Recommendations) was published on this day.
NG79_PUBLISHED = "2017-10-27"
# Before NG79, the PHE "Management of infection guidance for primary care" (October 2014 and January 2017
# editions) gave phenoxymethylpenicillin 500 mg four times a day for 7 days for acute sinusitis, as one of
# three choices with amoxicillin and doxycycline. We use it for the courses before October 2014 too: we did
# not read the earlier editions.
PRE_NG79_SINUSITIS_COURSE = "500 mg four times daily for 7 days"
# Synthea (US) product -> (UK product, UK short-course instruction). Other products are dropped:
# opioids and NSAIDs, which older people with kidney disease should not take, and paracetamol. NICE NG84
# 1.2.1 advises paracetamol as self-care, NHS England (2018) advises that a prescription for coughs,
# colds and acute sore throat should not routinely be offered, and a background course can duplicate
# an authored paracetamol repeat.
UK_MEDICINES = {
    # Synthea gives this product only for sinusitis. NICE NG79 table 1 (27 October 2017): the adult first
    # choice is phenoxymethylpenicillin 500 mg four times a day for 5 days; co-amoxiclav is first choice
    # only for people who are very unwell or at high risk because of comorbidity, which Synthea does not
    # record. For the courses before NG79, see PRE_NG79_SINUSITIS_COURSE.
    SINUSITIS_PRODUCT: (
        "Phenoxymethylpenicillin 250 mg tablet", "500 mg four times daily for 5 days"),
    "Amoxicillin 500 MG Oral Capsule": ("Amoxicillin 500 mg capsule", "500 mg three times daily for 5 days"),
    "Penicillin V Potassium 500 MG Oral Tablet": (
        "Phenoxymethylpenicillin 250 mg tablet", "500 mg four times daily for 10 days"),
    "Penicillin V Potassium 250 MG Oral Tablet": (
        "Phenoxymethylpenicillin 250 mg tablet", "500 mg four times daily for 10 days"),
    "Cefuroxime 250 MG Oral Tablet": ("Cefuroxime 250 mg tablet", "250 mg twice daily for 7 days"),
    "Doxycycline Monohydrate 100 MG Oral Tablet": (
        "Doxycycline 100 mg capsule", "200 mg on the first day, then 100 mg daily for 4 days"),
}
# Synthea (US CVX) vaccine -> UK vaccination name. The EHR tools read vaccinations as procedures.
FLU_VACCINATION = "Seasonal influenza vaccination"
PPV23 = "Pneumococcal polysaccharide vaccination (PPV23)"
UK_VACCINES = {
    "Influenza, split virus, trivalent, PF": "Seasonal influenza vaccination",
    "Influenza, seasonal, injectable, preservative free": "Seasonal influenza vaccination",
    "pneumococcal polysaccharide vaccine, 23 valent": PPV23,
}
# Synthea gives COVID-19 and shingles vaccines by the US schedule. uk_vaccinations() writes the COVID-19, shingles
# and RSV vaccinations of the NHS programme in England. birthDate holds only the year, so each rule uses only
# the days that suit every birth day of that year.
#
# Flu: from the season in which a person turns 65 (NHS England flu letters 2019/20 and 2023/24). Supply starts
# in September; NHS England started the campaign for older adults on 11 September 2023, 3 October 2024 and
# 1 October 2025.
FLU_CAMPAIGN_START = {2023: date(2023, 9, 11), 2024: date(2024, 10, 3), 2025: date(2025, 10, 1)}
# COVID-19: first dose for people aged 70 and over from 18 January 2021, all offered by 14 February 2021
# (GOV.UK); second dose up to 12 weeks later (UK CMOs, 30 December 2020); 94.7% of people aged 80 and over at
# home had a first dose by March 2021 (Curtis 2022, https://doi.org/10.3399/BJGP.2021.0376).
COVID_FIRST_DOSE, COVID_PRIMARY_UPTAKE = date(2021, 1, 18), 0.947
# Later campaigns: the days used (April-May in spring and October-November in autumn, inside each campaign),
# the minimum age, and the uptake in that age group (NHS England and UKHSA reports). Uptake for autumn 2021,
# spring 2023, autumn 2023 and spring 2024 is not in the sources: each uses the lower sourced value of the
# campaigns before and after it.
COVID_CAMPAIGNS = [
    (date(2021, 10, 1), date(2021, 11, 30), 50, 0.86),  # also at least 6 months after the second dose
    (date(2022, 4, 1), date(2022, 5, 31), 75, 0.86),
    (date(2022, 10, 1), date(2022, 11, 30), 50, 0.828),
    (date(2023, 4, 17), date(2023, 5, 31), 75, 0.593),
    (date(2023, 10, 1), date(2023, 11, 30), 65, 0.593),
    (date(2024, 4, 15), date(2024, 5, 31), 75, 0.593),
    (date(2024, 10, 3), date(2024, 11, 30), 65, 0.593),
    (date(2025, 4, 1), date(2025, 5, 31), 75, 0.581),
    (date(2025, 10, 1), date(2025, 11, 30), 75, 0.617),
    (date(2026, 4, 13), date(2026, 5, 31), 75, 0.548),
]
# Shingles (Zostavax, one dose): from 1 September 2013 at age 70 by age on 1 September; from 1 April 2017 on the
# 70th birthday; catch-up from the 78th birthday until 1 September 2021 for people born before September 1942;
# each cohort until the 80th birthday (PHE annual report 2019/20). About 60% had it in the first year (GOV.UK
# first-year report). Shingrix replaced Zostavax for new cohorts from 1 September 2023. Zostavax stayed for older
# cohorts until 1 November 2024 (GOV.UK), but we write no dose after 31 August 2023 (our simplification).
SHINGLES_UPTAKE, ZOSTAVAX_LAST = 0.6, date(2023, 8, 31)
# GPs re-instated the shingles programme from 1 July 2020 (PHE annual report 2019/20), after the first COVID-19
# lockdown from 23 March 2020. A shingles day in that pause moves later by the length of the pause (our choice).
SHINGLES_PAUSE = (date(2020, 3, 23), date(2020, 7, 1))
# RSV (Abrysvo, one dose): from 1 September 2024 for people aged 75 to 79 on that day, and on the 75th birthday
# after it (UKHSA letter 2024); 64.8% of the catch-up cohorts had it by 31 August 2025 (UKHSA 2025). The change
# for people aged 80 and over from 1 April 2026 is not written (our simplification).
RSV_UPTAKE = 0.648


# Synthea LOINC code -> the label of a UK GP record. The authored record uses plain labels without codes.
HEIGHT = "8302-2"
OBSERVATION_LABELS = {
    "718-7": "Haemoglobin", "4544-3": "Haematocrit", "789-8": "Red blood cell count",
    "787-2": "Mean cell volume", "785-6": "Mean cell haemoglobin", "786-4": "Mean cell haemoglobin concentration",
    "6690-2": "White blood cell count", "777-3": "Platelet count", "32623-1": "Mean platelet volume",
    HEIGHT: "Height", SMOKING_STATUS: "Smoking status", "8310-5": "Body temperature",
}
UNIT_LABELS = {"10*9/L": "10^9/L", "10*12/L": "10^12/L", "Cel": "°C"}
DATE_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}T")


def history_end(case: dict) -> date:
    """Return the day the background history ends: GAP_DAYS before the baseline assessment."""
    return date.fromisoformat(str(case["baseline"]["date"])) - timedelta(days=GAP_DAYS)


def vaccination_end(case: dict) -> date:
    """Return the last day of the vaccinations: GAP_DAYS before the story starts. The patient keeps attending the
    practice after the background history. A vaccination in the month before the story would add a cause of new
    symptoms that the scenario does not hold (our choice)."""
    return date.fromisoformat(str(case["start_date"])) - timedelta(days=GAP_DAYS)


def write_empty_modules(folder: Path) -> None:
    """Write an empty module for each top-level Synthea module that is not in ACUTE_MODULES."""
    with zipfile.ZipFile(SYNTHEA_DIR / "synthea.jar") as jar:
        names = [n[len("modules/"):-len(".json")] for n in jar.namelist()
                 if n.startswith("modules/") and n.endswith(".json") and n.count("/") == 1]
    for name in names:
        if name in ACUTE_MODULES:
            continue
        states = {"Initial": {"type": "Initial", "direct_transition": "Terminal"}, "Terminal": {"type": "Terminal"}}
        (folder / f"{name}.json").write_text(json.dumps({"name": name, "states": states}))


def run_synthea(case: dict, end: date, modules: Path) -> dict:
    """Run Synthea for one living patient of the case's sex and age. Return its bundle."""
    out = SYNTHEA_DIR / "out" / case["id"]
    shutil.rmtree(out, ignore_errors=True)
    seed = str(zlib.crc32(case["id"].encode()) % 2**31)
    age = end.year - int(case["patient"]["birth_year"])
    gender = "F" if case["patient"]["gender"] == "female" else "M"
    command = [
        JAVA, "-Duser.timezone=Europe/London", "-jar", str(SYNTHEA_DIR / "synthea.jar"),
        "-s", seed, "-cs", seed, "-p", "1", "-g", gender, "-a", f"{age}-{age}",
        "-r", end.strftime("%Y%m%d"), "-e", end.strftime("%Y%m%d"), "-d", str(modules),
        f"--exporter.baseDirectory={out}/",
        "--exporter.fhir.export=true",
        "--exporter.hospital.fhir.export=false",
        "--exporter.practitioner.fhir.export=false",
        f"--exporter.years_of_history={YEARS_OF_HISTORY}",
        "--generate.only_alive_patients=true",
    ]
    subprocess.run(command, cwd=SYNTHEA_DIR, check=True, capture_output=True)
    for path in sorted((out / "fhir").glob("*.json")):
        bundle = json.loads(path.read_text())
        patient = bundle["entry"][0]["resource"]
        if patient["resourceType"] == "Patient" and "deceasedDateTime" not in patient:
            return bundle
    raise RuntimeError(f"{case['id']}: Synthea made no living patient")


def strip_references(value):
    """Remove every reference to another resource. The subject is set again later."""
    if isinstance(value, dict):
        if "reference" in value:
            return None
        kept = {k: strip_references(v) for k, v in value.items()}
        return {k: v for k, v in kept.items() if v not in (None, {}, [])}
    if isinstance(value, list):
        kept = [strip_references(v) for v in value]
        return [v for v in kept if v not in (None, {}, [])]
    return value


def codes(resource: dict) -> set[str]:
    concepts = [resource.get("code", {}), *(c.get("code", {}) for c in resource.get("component", []))]
    return {c.get("code") for concept in concepts for c in concept.get("coding", [])}


def keep(resource: dict) -> bool:
    kind = resource["resourceType"]
    if kind not in KEEP_TYPES or DROP_TEXT.search(json.dumps(resource)):
        return False
    if kind == "Condition":
        status = resource.get("clinicalStatus", {}).get("coding", [{}])[0].get("code")
        return status == "resolved" and "(disorder)" in resource.get("code", {}).get("text", "")
    if kind == "MedicationRequest":
        name = resource.get("medicationCodeableConcept", {}).get("text")
        return resource.get("status") in {"completed", "stopped"} and name in UK_MEDICINES
    if kind == "Immunization":
        # Synthea's COVID-19 doses follow the US schedule; uk_vaccinations() writes the UK doses.
        return resource.get("vaccineCode", {}).get("text", "") in UK_VACCINES
    if kind == "Observation":
        categories = {
            c.get("code") for cat in resource.get("category", []) for c in cat.get("coding", [])
        }
        if "social-history" in categories and SMOKING_STATUS not in codes(resource):
            return False
        return not (codes(resource) & DROP_LOINC or categories & DROP_OBSERVATION_CATEGORIES)
    return True


def case_end(case: dict) -> str:
    return history_end(case).isoformat()


def resource_date(resource: dict) -> str:
    for key in (
        "effectiveDateTime", "performedDateTime", "occurrenceDateTime", "onsetDateTime", "authoredOn", "recordedDate"
    ):
        if key in resource:
            return resource[key]
    for key in ("performedPeriod", "period", "effectivePeriod"):
        if key in resource:
            return resource[key].get("start", "")
    return ""


def condition_codes(resource: dict) -> set[str]:
    return {c.get("code") for c in resource.get("code", {}).get("coding", [])}


def reason_codes(resource: dict) -> set[str]:
    return {c.get("code") for reason in resource.get("reasonCode", []) for c in reason.get("coding", [])}


def to_uk(resource: dict) -> dict:
    """Return the resource in UK terms: UK medicine names and doses, vaccinations, units."""
    if resource["resourceType"] == "MedicationRequest":
        name = resource["medicationCodeableConcept"]["text"]
        product, instruction = UK_MEDICINES[name]
        if name == SINUSITIS_PRODUCT and resource["authoredOn"][:10] < NG79_PUBLISHED:
            instruction = PRE_NG79_SINUSITIS_COURSE
        resource = {k: v for k, v in resource.items() if k not in {"dosageInstruction", "medicationCodeableConcept"}}
        return {**resource, "medicationCodeableConcept": {"text": product},
                "dosageInstruction": [{"text": instruction}], "courseOfTherapyType": {"text": "Short course"}}
    if resource["resourceType"] == "Immunization":
        name = UK_VACCINES[resource["vaccineCode"]["text"]]
        return {"resourceType": "Procedure", "status": "completed", "code": {"text": name},
                "performedDateTime": resource["occurrenceDateTime"]}
    return to_uk_units(resource)


def to_uk_units(resource: dict) -> dict:
    """Return the resource with its result in UK units and with clinical precision."""
    quantity = resource.get("valueQuantity")
    if not quantity or "value" not in quantity:
        return resource
    value = quantity["value"]
    code = next(iter(codes(resource) & UK_UNITS.keys()), None)
    if code:
        unit, factor, decimals = UK_UNITS[code]
        value *= factor
    else:
        unit = UK_COUNT_UNITS.get(quantity.get("unit"), quantity.get("unit"))
        decimals = 0 if abs(value) >= 100 else 1
    value = round(value, decimals) if decimals else round(value)
    quantity = {**quantity, "value": value, "unit": unit, "code": unit}
    return {**resource, "valueQuantity": quantity}


def label(text: str) -> str:
    """Return a SNOMED CT label without its semantic tag: "Acute bronchitis (disorder)" -> "Acute bronchitis"."""
    return re.sub(r" \((disorder|finding|procedure)\)$", "", text)


def recode_acute_infections(entries: dict[str, dict]) -> dict[str, dict]:
    """Return the resources, with UK labels for acute sinusitis and for a streptococcal sore throat."""
    treated = {  # visits that gave an antibiotic: every kept medicine is one
        r["encounter"]["reference"] for r in entries.values()
        if r["resourceType"] == "MedicationRequest" and r["medicationCodeableConcept"]["text"] in UK_MEDICINES
    }
    out = dict(entries)
    for url, r in entries.items():
        if r["resourceType"] != "Condition":
            continue
        if condition_codes(r) & SINUSITIS_CODES:
            out[url] = {**r, "code": {"text": ACUTE_SINUSITIS}}
        elif STREP_SORE_THROAT in condition_codes(r):
            treatment = TREATED_SORE_THROAT if r["encounter"]["reference"] in treated else UNTREATED_SORE_THROAT
            out[url] = {**r, "code": {"text": treatment}}
    return out


def move_to_open_days(entries: dict[str, dict]) -> dict[str, dict]:
    """Return the resources, with each visit on a weekend or bank holiday moved to the next open day.

    Synthea books visits on any day. The visit and every resource that it holds move together.
    """
    moves = {}
    for url, r in entries.items():
        if r["resourceType"] != "Encounter":
            continue
        day = date.fromisoformat(r["period"]["start"][:10])
        if gp_closed(day):
            moves[url] = (day.isoformat(), open_day(day).isoformat())
    out = {}
    for url, r in entries.items():
        move = moves.get(url) or moves.get(r.get("encounter", {}).get("reference"))
        out[url] = json.loads(json.dumps(r).replace(f'"{move[0]}', f'"{move[1]}')) if move else r
    return out


def consultations(entries: dict[str, dict]) -> dict[str, dict]:
    """Return the resources, with each visit that diagnosed a kept condition as a GP consultation.

    The other visits are dropped: Synthea's yearly physical examinations, check-ups, urgent-care
    screening visits and vaccine visits are US routines. Their results and vaccinations stay.
    """
    reasons: dict[str, list[str]] = {}
    for r in entries.values():
        if r["resourceType"] == "Condition" and "encounter" in r:
            reasons.setdefault(r["encounter"]["reference"], []).append(label(r["code"]["text"]))
    out = {}
    for url, r in entries.items():
        if r["resourceType"] == "Encounter":
            if url not in reasons:
                continue
            r = {**r, "type": [{"text": "GP consultation"}], "reasonCode": [{"text": t} for t in reasons[url]]}
        out[url] = r
    return out


def latest_only(resources: list[dict], loinc: str) -> list[dict]:
    """Return the resources with only the latest result of `loinc`.

    Synthea records height and smoking status at every yearly examination, with the same value.
    """
    found = [r for r in resources if loinc in codes(r)]
    latest = max(found, key=resource_date, default=None)
    return [r for r in resources if loinc not in codes(r) or r is latest]


def uk_haemoglobin(resources: list[dict], sex: str) -> list[dict]:
    """Return the resources with each haemoglobin moved from the Synthea range into UK_HAEMOGLOBIN for the sex."""
    (low, high), (new_low, new_high) = SYNTHEA_HAEMOGLOBIN, UK_HAEMOGLOBIN[sex]
    out = []
    for r in resources:
        if r["resourceType"] == "Observation" and HAEMOGLOBIN in codes(r) and "valueQuantity" in r:
            value = new_low + (r["valueQuantity"]["value"] - low) * (new_high - new_low) / (high - low)
            r = {**r, "valueQuantity": {**r["valueQuantity"], "value": round(value)}}
        out.append(r)
    return out


def uk_mchc(resources: list[dict], sex: str) -> list[dict]:
    """Return the resources with each MCHC moved from SYNTHEA_MCHC into UK_MCHC. The value keeps its place in the
    Synthea range, inside the part of UK_MCHC that keeps the MCH of that blood count in UK_MCH and its haematocrit
    in UK_HAEMATOCRIT for the sex."""
    def values(code):
        return {r["effectiveDateTime"]: r["valueQuantity"]["value"] for r in resources
                if r["resourceType"] == "Observation" and code in codes(r) and "valueQuantity" in r}
    mcv, haemoglobin = values(MCV), values(HAEMOGLOBIN)
    out = []
    for r in resources:
        when = r.get("effectiveDateTime")
        if r["resourceType"] == "Observation" and MCHC in codes(r) and when in mcv and when in haemoglobin:
            hct_low, hct_high = UK_HAEMATOCRIT[sex]
            low = max(UK_MCHC[0], UK_MCH[0] * 1000 / mcv[when], haemoglobin[when] / hct_high)
            high = min(UK_MCHC[1], UK_MCH[1] * 1000 / mcv[when], haemoglobin[when] / hct_low)
            if low > high:
                raise ValueError(f"No MCHC keeps the blood count of {when} in the UK ranges")
            place = (r["valueQuantity"]["value"] - SYNTHEA_MCHC[0]) / (SYNTHEA_MCHC[1] - SYNTHEA_MCHC[0])
            r = {**r, "valueQuantity": {**r["valueQuantity"], "value": round(low + place * (high - low))}}
        out.append(r)
    return out


def consistent_red_cell_indices(resources: list[dict]) -> list[dict]:
    """Return the resources with each blood count's haematocrit, red cell count and MCH derived from its
    haemoglobin (g/L), MCV (fL) and MCHC (g/L), as an analyser reports them."""
    counts: dict[str, dict[str, float]] = {}
    for r in resources:
        if r["resourceType"] == "Observation" and "valueQuantity" in r:
            for code in codes(r) & {HAEMOGLOBIN, MCV, MCHC}:
                counts.setdefault(r["effectiveDateTime"], {})[code] = r["valueQuantity"]["value"]
    out = []
    for r in resources:
        count = counts.get(r.get("effectiveDateTime"), {})
        code = next(iter(codes(r) & {HAEMATOCRIT, RED_CELLS, MCH}), None) if r["resourceType"] == "Observation" else None
        if code and len(count) == 3:
            haematocrit = count[HAEMOGLOBIN] / count[MCHC]
            value = {
                HAEMATOCRIT: round(haematocrit, 2),
                RED_CELLS: round(haematocrit / count[MCV] * 1000, 2),
                MCH: round(count[MCV] * count[MCHC] / 1000, 1),
            }[code]
            r = {**r, "valueQuantity": {**r["valueQuantity"], "value": value}}
        out.append(r)
    return out


def flu_season_start(season: int) -> date:
    return FLU_CAMPAIGN_START.get(season, date(season, 9, 1))


def flu_vaccinations_in_season(resources: list[dict], birth_year: int, first: date, last: date) -> list[dict]:
    """Return the resources with the flu vaccinations of the NHS programme: one in each season from age 65.

    Synthea gives the flu vaccine at the yearly check-up, in any month and before age 65. A dose from the campaign
    start to 31 December stays. A dose in another month moves to October, in the season nearest to it that is
    free and inside the history. A dose in a season before birth_year + 65, or with no free season, is dropped.
    """
    def day_of(r: dict) -> date:
        return date.fromisoformat(r["performedDateTime"][:10])

    def campaign_season(day: date) -> int | None:
        return day.year if day.month >= 9 and day >= flu_season_start(day.year) else None

    flu = [r for r in resources if r.get("code", {}).get("text") == FLU_VACCINATION]
    out = [r for r in resources if r.get("code", {}).get("text") != FLU_VACCINATION]
    taken = set()
    for r in flu:
        season = campaign_season(day_of(r))
        if season is not None and season >= birth_year + 65 and season not in taken:
            taken.add(season)
            out.append(r)
    for r in flu:
        day = day_of(r)
        if campaign_season(day) is not None:
            continue
        for season in (day.year - 1, day.year) if day.month <= 3 else (day.year, day.year - 1):
            start = max(flu_season_start(season), date(season, 10, 1))
            target = open_day(start + timedelta(days=zlib.crc32(r["performedDateTime"].encode()) % 20))
            if season >= birth_year + 65 and season not in taken and first <= target <= last:
                taken.add(season)
                out.append({**r, "performedDateTime": target.isoformat()})
                break
    return out


def flu_after_history(resources: list[dict], case: dict, last: date, end: date) -> list[dict]:
    """Return the resources with one flu vaccination in each season after the history, up to `end`.

    Synthea runs only to the end of the history (`last`). A patient who had the flu vaccine in the season before the
    one in which the history ends keeps having it in each season that starts after `last` (our choice). A season that
    started inside the history keeps what Synthea gave. The day follows flu_vaccinations_in_season.
    """
    def season_of(day: date) -> int:
        return day.year if day.month >= 9 else day.year - 1

    birth_year = case["patient"]["birth_year"]
    seasons = {season_of(date.fromisoformat(r["performedDateTime"][:10]))
               for r in resources if r.get("code", {}).get("text") == FLU_VACCINATION}
    if last.year - 1 not in seasons:
        return resources
    out = list(resources)
    for season in range(last.year, end.year + 1):
        if season in seasons or season < birth_year + 65 or flu_season_start(season) <= last:
            continue
        start = max(flu_season_start(season), date(season, 10, 1))
        target = open_day(start + timedelta(days=zlib.crc32(f"{case['id']}:flu-{season}".encode()) % 20))
        if target <= end:
            out.append({"resourceType": "Procedure", "status": "completed", "code": {"text": FLU_VACCINATION},
                        "performedDateTime": target.isoformat()})
    return out


def ppv23_from_66(resources: list[dict], birth_year: int) -> list[dict]:
    """Return the resources with the PPV23 vaccination on the first flu vaccination day from birth_year + 66.

    The NHS offers PPV23 from age 65 (Green Book, pneumococcal chapter). Synthea gives it on the 65th birthday, but birthDate
    holds only the year, so a dose in birth_year + 65 can fall before the birthday. The dose is dropped when no
    flu vaccination day is left.
    """
    flu_days = sorted(
        r["performedDateTime"][:10] for r in resources
        if r.get("code", {}).get("text") == FLU_VACCINATION and r["performedDateTime"][:4] >= str(birth_year + 66)
    )
    out = []
    for r in resources:
        if r.get("code", {}).get("text") == PPV23 and r["performedDateTime"][:4] < str(birth_year + 66):
            if not flu_days:
                continue
            r = {**r, "performedDateTime": flu_days[0]}
        out.append(r)
    return out


def shingles_days(birth_year: int) -> tuple[date, date]:
    """Return the first and last day on which the patient was in a Zostavax cohort, for each birth day of the year."""
    if birth_year <= 1942:  # catch-up cohort, from the 78th birthday
        start, end = date(birth_year + 79, 1, 1), min(date(birth_year + 79, 12, 31), date(2021, 8, 31))
    elif birth_year <= 1945:  # the cohorts of 2013 to 2016, by age on 1 September
        start, end = date(birth_year + 71, 9, 1), date(birth_year + 79, 12, 31)
    else:  # the start for births from September 1946 to March 1947 is not confirmed, so use 2018
        start, end = date(max(birth_year + 71, 2018), 1, 1), date(birth_year + 79, 12, 31)
    return start, min(end, ZOSTAVAX_LAST)


def rsv_days(birth_year: int) -> tuple[date, date] | None:
    """Return the days for the RSV vaccination: autumn 2024 for the catch-up cohort, early 2025 for births in 1949."""
    if 1945 <= birth_year <= 1948:
        return date(2024, 9, 2), date(2024, 11, 29)
    if birth_year == 1949:
        return date(2025, 1, 2), date(2025, 3, 31)
    return None


def uk_vaccinations(case: dict, first: date, last: date) -> list[dict]:
    """Return the COVID-19, shingles and RSV vaccinations of the NHS programme for the patient, as Procedures.

    One draw for each patient decides each vaccine: the patient has every vaccine with an uptake above the draw. So
    a patient with a COVID-19 booster also has the first two doses.
    """
    birth_year = case["patient"]["birth_year"]
    draw = zlib.crc32(case["id"].encode()) % 1000 / 1000

    def day_in(name: str, start: date, end: date) -> date:
        days = min((end - start).days + 1, 365)
        return open_day(start + timedelta(days=zlib.crc32(f"{case['id']}:{name}".encode()) % days))

    doses = []
    if draw < COVID_PRIMARY_UPTAKE:
        first_dose = day_in("covid-first", COVID_FIRST_DOSE, COVID_FIRST_DOSE + timedelta(days=25))
        second_dose = day_in("covid-second", first_dose + timedelta(days=70), first_dose + timedelta(days=84))
        doses += [(first_dose, "COVID-19 vaccination, first dose"), (second_dose, "COVID-19 vaccination, second dose")]
        for start, end, age, uptake in COVID_CAMPAIGNS:
            if draw < uptake and start.year - birth_year > age:
                start = max(start, second_dose + timedelta(days=183))
                doses.append((day_in(f"covid-{start.year}-{start.month}", start, end), "COVID-19 vaccination, booster dose"))
    if draw < SHINGLES_UPTAKE:
        day = day_in("shingles", *shingles_days(birth_year))
        if SHINGLES_PAUSE[0] <= day < SHINGLES_PAUSE[1]:
            day = open_day(day + (SHINGLES_PAUSE[1] - SHINGLES_PAUSE[0]))
        doses.append((day, "Shingles vaccination"))
    if draw < RSV_UPTAKE and rsv_days(birth_year):
        doses.append((day_in("rsv", *rsv_days(birth_year)), "Respiratory syncytial virus vaccination"))
    return [
        {"resourceType": "Procedure", "status": "completed", "code": {"text": name}, "performedDateTime": day.isoformat()}
        for day, name in doses if first <= day <= last
    ]


def uk_counts(resources: list[dict]) -> list[dict]:
    """Return the resources with each white cell and platelet count moved linearly into the UK_COUNTS range."""
    out = []
    for r in resources:
        loinc = next(iter(codes(r) & UK_COUNTS.keys()), None) if r["resourceType"] == "Observation" else None
        if loinc and "valueQuantity" in r:
            (low, high), (new_low, new_high), digits = UK_COUNTS[loinc]
            value = new_low + (r["valueQuantity"]["value"] - low) * (new_high - new_low) / (high - low)
            r = {**r, "valueQuantity": {**r["valueQuantity"], "value": round(value, digits) if digits else round(value)}}
        out.append(r)
    return out


def dates_only(value):
    """Return the value with each date and time cut to its date."""
    if isinstance(value, dict):
        return {k: dates_only(v) for k, v in value.items()}
    if isinstance(value, list):
        return [dates_only(v) for v in value]
    return value[:10] if isinstance(value, str) and DATE_TIME.match(value) else value


def as_record(resource: dict) -> dict:
    """Return the resource in the form of the authored record: plain UK labels and dates without a time.

    Synthea gives US code displays and a time of day, mostly between midnight and 07:00, when no
    practice is open. The authored record gives dates only.
    """
    r = {k: v for k, v in dates_only(resource).items()
         if k not in {"meta", "text", "identifier", "issued", "abatementDateTime"}}
    kind = r["resourceType"]
    if kind == "Observation":
        (name,) = {OBSERVATION_LABELS[c] for c in codes(r) if c in OBSERVATION_LABELS}
        r["code"] = {"text": name}
        r["category"] = [{"text": c["code"]} for cat in r.get("category", []) for c in cat.get("coding", [])]
        if "valueQuantity" in r:
            unit = r["valueQuantity"]["code"]
            r["valueQuantity"] = {**r["valueQuantity"], "unit": UNIT_LABELS.get(unit, unit)}
        if "valueCodeableConcept" in r:
            r["valueCodeableConcept"] = {"text": label(r["valueCodeableConcept"]["text"])}
    elif kind == "Condition":
        r = {**{k: v for k, v in r.items() if k != "category"}, "code": {"text": label(r["code"]["text"])},
             "clinicalStatus": {"coding": [{"code": "resolved"}], "text": "resolved"},
             "verificationStatus": {"coding": [{"code": "confirmed"}], "text": "confirmed"}}
    elif kind == "Encounter":
        r = {"resourceType": kind, "status": r["status"], "class": {"code": "AMB", "display": "ambulatory"},
             "type": r["type"], "period": {"start": r["period"]["start"], "end": r["period"]["start"]},
             "reasonCode": r["reasonCode"]}
    elif kind == "Procedure":
        if "performedPeriod" in r:
            r["performedDateTime"] = r.pop("performedPeriod")["start"]
        r["code"] = {"text": label(r["code"]["text"])}
    return r


def background(case: dict, bundle: dict) -> list[dict]:
    prefix = case["patient"]["id"].lower().replace("-", "")
    entries = move_to_open_days(recode_acute_infections({e["fullUrl"]: e["resource"] for e in bundle["entry"]}))
    # A visit or result made for a condition that the filter drops would show that condition. The rule
    # works per episode: a dropped episode of acute bronchitis does not remove the kept episodes.
    conditions = [r for r in entries.values() if r["resourceType"] == "Condition"]
    kept_codes = set().union(*(condition_codes(r) for r in conditions if keep(r)))
    dropped = set().union(*(condition_codes(r) for r in conditions if not keep(r))) - kept_codes
    dropped_visits = {r["encounter"]["reference"] for r in conditions if not keep(r) and "(disorder)" in r["code"]["text"]}
    entries = {
        url: r for url, r in entries.items()
        if keep(r) and not reason_codes(r) & dropped and dropped_visits.isdisjoint({url, r.get("encounter", {}).get("reference")})
    }
    start = date(history_end(case).year - YEARS_OF_HISTORY, history_end(case).month, 1).isoformat()
    resources = [to_uk(r) for r in consultations(entries).values() if start <= resource_date(r)[:10] <= case_end(case)]
    first, last = date.fromisoformat(start), history_end(case)
    resources = flu_vaccinations_in_season(resources, case["patient"]["birth_year"], first, last)
    resources = flu_after_history(resources, case, last, vaccination_end(case))
    resources = ppv23_from_66(resources, case["patient"]["birth_year"])
    resources += uk_vaccinations(case, first, vaccination_end(case))
    resources = uk_counts(uk_haemoglobin(resources, case["patient"]["gender"]))
    resources = uk_mchc(resources, case["patient"]["gender"])
    resources = consistent_red_cell_indices(resources)
    resources = latest_only(latest_only(resources, HEIGHT), SMOKING_STATUS)
    resources = sorted(resources, key=resource_date)[-BACKGROUND_SIZE:]
    out = []
    for index, resource in enumerate(resources, start=1):
        item = as_record(strip_references(resource))
        item["id"] = f"{prefix}-bg-{index:04d}"
        item["meta"] = {"tag": [SYNTHETIC_TAG]}
        item["subject"] = {"reference": f"Patient/{case['patient']['id']}"}
        out.append(item)
    return out


def main() -> int:
    manifest = yaml.safe_load((SCENARIOS / "manifest.yaml").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="synthea-modules-") as folder:
        modules = Path(folder)
        write_empty_modules(modules)
        for entry in manifest["cases"]:
            case = yaml.safe_load((SCENARIOS / entry["file"]).read_text())
            end = history_end(case)
            resources = background(case, run_synthea(case, end, modules))
            document = {"scenario_id": case["id"], "history_end": end.isoformat(), "resources": resources}
            (OUT / f"{case['id']}.json").write_text(json.dumps(document, indent=1) + "\n")
            print(f"{case['id']}: {len(resources)} resources, history ends {end}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
