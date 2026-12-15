"""Report clinical plausibility problems in the scenario cases and their built FHIR fixtures.

`build.py --check` checks the structure of a case. This script checks that the clinical facts
agree with each other and with real UK practice. It reads the case YAML and the built fixture,
so run `build.py --check` first. It reports problems and does not change any file.

    poetry run python scenarios/check_plausibility.py                  # all cases
    poetry run python scenarios/check_plausibility.py scenarios/cases/pill_organizer_error.yaml

Each rule is one function that returns messages. Each rule names its source: a NICE
recommendation, a summary of product characteristics (SmPC), a published equation, or a study
of real UK practice. A threshold comes from the source when the source gives one. Where real
practice differs from the guideline, the threshold follows real practice, so that the check
reports only what a UK record would rarely show. Rules marked "record logic" check that the
record agrees with itself and need no clinical source.
"""

from __future__ import annotations

import calendar
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import yaml
from chronic_history import BP_DRUG, OTHER_INDICATION, ckd_epi_2009, mdrd_175
from synthea_background import NG79_PUBLISHED
from uk_calendar import gp_closed

SCENARIOS = Path(__file__).resolve().parent
CASES = SCENARIOS / "cases"
FIXTURES = SCENARIOS / "fixtures" / "fhir"
ISO = re.compile(r"\d{4}-\d\d-\d\d")

DEMENTIA_DRUG = re.compile(r"donepezil|rivastigmine|galantamine|memantine", re.I)
DIAGNOSTIC_SCAN = re.compile(r"work-up|memory", re.I)

# Starting dose of a cholinesterase inhibitor: the shortest time before the first increase (SmPC 4.2).
# - Donepezil (https://www.medicines.org.uk/emc/product/10116/smpc): "at least one month", a calendar month.
# - Galantamine (https://www.medicines.org.uk/emc/product/11162/smpc): 8 mg/day for 4 weeks.
# - Rivastigmine patch (https://www.medicines.org.uk/emc/product/8510/smpc): a minimum of four weeks.
# - Rivastigmine capsules (https://www.medicines.org.uk/emc/product/4839/smpc): "a minimum of two weeks".
CHOLINESTERASE_INHIBITOR = re.compile(r"donepezil|galantamine|rivastigmine", re.I)

# Highest starting dose (SmPC 4.2). Levothyroxine (https://www.medicines.org.uk/emc/product/6441/smpc): over
# 50 years, "initially, it is not advisable to exceed 50 micrograms daily". Ramipril for hypertension
# (https://www.medicines.org.uk/emc/product/10157/smpc): "an initial recommended dose of 2.5 mg daily".
MAX_START_DOSE = {"levothyroxine": 50, "ramipril": 2.5}

# Monitoring around an antihypertensive start or dose change: a blood pressure within 6 weeks, and for an ACE
# inhibitor or ARB a potassium within 3 weeks. SPS monitoring of ACE inhibitors and ARBs, hypertension (2025):
# https://www.sps.nhs.uk/monitorings/ace-inhibitors-and-angiotensin-ii-receptor-blockers-monitoring/
# It gives renal function and electrolytes within 1 to 2 weeks and blood pressure within 1 month; the windows
# add a margin, and the blood pressure check for the other drugs is our choice. Many real records miss the
# 2-week test (Schmidt 2017, https://doi.org/10.1136/bmjopen-2016-012818), so this rule is a convention of the
# generated history. No case holds an ACE inhibitor or ARB now; the rule is for new cases.
ACE_OR_ARB = re.compile(r"pril|sartan", re.I)
FOLLOW_UP_DAYS = {"Blood pressure": 42, "Serum potassium": 21}

# The laboratory calculates eGFR from the creatinine of the same sample, so only rounding separates the
# two values. The record names the equation. UK Kidney Association safety alert 2023
# (https://ukkidney.org/sites/default/files/UKKA%20Website%20-%20UKKA%20Safety%20Alert%20eGFR%202023_0.pdf)
# and NICE NG203 1.1.2: CKD-EPI 2009 without the ethnicity factor; in 2022, 32% of UK analysers still
# used MDRD. The equations are in chronic_history.py, which also writes the generated results.
EGFR_TOLERANCE = 0.05
EQUATIONS = {"CKD-EPI": ckd_epi_2009, "MDRD": mdrd_175}
CKD_EPI_PUBLISHED = "2009-05-05"  # Levey 2009, https://doi.org/10.7326/0003-4819-150-9-200905050-00006

# Monitoring that NICE recommends at least once a year (result or encounter name -> what needs it):
# - TSH on levothyroxine: NG145 1.4.3 (https://www.nice.org.uk/guidance/ng145/chapter/Recommendations)
# - annual review for hypertension: NG136 1.4.24 (https://www.nice.org.uk/guidance/ng136/chapter/Recommendations)
# - eGFR in CKD G3a or worse: NG203 1.3.2, table 2 (https://www.nice.org.uk/guidance/ng203/chapter/Recommendations)
# - full lipid profile on a statin: NG238 1.11.9 and 1.11.10 (https://www.nice.org.uk/guidance/ng238/chapter/Recommendations)
# - HbA1c every 6 months in type 2 diabetes: NG28 1.5.1
#   (https://www.nice.org.uk/guidance/ng28/chapter/Blood-glucose-management)
# Real practice is less regular: in 11 UK practices, 88.1% of levothyroxine users had a thyroid test
# in the previous 12 months (Okosieme 2011, https://doi.org/10.1093/qjmed/hcq222), so about 1 in 8
# had a gap longer than 12 months. No source gives the share with longer gaps. PINCER counts an ACE
# inhibitor or loop diuretic at age 75 or over with no urea and electrolytes in the preceding 15 months
# as a prescribing error (Avery 2012, https://doi.org/10.1016/S0140-6736(11)61817-5). The check uses the
# same 15 months for every test; for the other tests this is our extension of PINCER. For HbA1c, UK
# practices also retest after more than 1 year (Hirst 2019, https://doi.org/10.1111/dme.13810).
MAX_MONITORING_GAP_DAYS = 457  # 15 months
MONITORING = {
    "Thyroid stimulating hormone": r"levothyroxine",
    "Long-term conditions annual review": r"hypertension",
    "Estimated glomerular filtration rate": r"kidney disease",
    "LDL cholesterol": r"statin",
    "Haemoglobin A1c": r"diabetes",
}

# Red cell indices (Lab Tests Online UK, https://labtestsonline.org.uk/tests/full-blood-count-fbc):
# the haematocrit is the fraction of blood that is red cells, MCV the mean red cell volume, MCH the mean
# haemoglobin in one red cell, and MCHC the haemoglobin concentration inside red cells. So
# MCHC = Hb / Hct, MCV = Hct / RBC and MCH = Hb / RBC, and an analyser reports all of them from one sample.
INDEX_TOLERANCE = 0.03

# NICE NG79 1.1.1 (https://www.nice.org.uk/guidance/ng79/chapter/Recommendations): no antibiotic for
# acute sinusitis of 10 days or less. Real UK GPs still prescribe an antibiotic at 88% to 91% of
# sinusitis consultations (Pouwels 2018, https://doi.org/10.1093/jac/dkx502; Gulliford 2014,
# https://doi.org/10.1136/bmjopen-2014-006245). So an antibiotic for sinusitis is realistic. A record
# that codes the infection as viral and gives an antibiotic for it on the same day contradicts itself.
ANTIBIOTIC = re.compile(
    r"amoxi|penicillin|clarithromycin|erythromycin|azithromycin|doxycycline|cef|ciprofloxacin|trimethoprim|nitrofurantoin",
    re.I,
)


# Access to case and fixture data


def load(path: Path) -> tuple[dict, list[dict]]:
    case = yaml.safe_load(path.read_text())
    fixture = next(FIXTURES.glob(f"*/{case['id']}.json"))
    return case, json.loads(fixture.read_text())["agent_visible"]["resources"]


def text(resource: dict) -> str:
    concept = resource.get("code") or resource.get("medicationCodeableConcept") or {}
    if not concept and resource.get("type"):
        kind = resource["type"]  # a list in Encounter, one concept in DocumentReference
        concept = kind[0] if isinstance(kind, list) else kind
    return concept.get("text") or (concept.get("coding") or [{}])[0].get("display", "")


def day(resource: dict) -> str:
    for key in ("effectiveDateTime", "authoredOn", "performedDateTime", "onsetDateTime", "recordedDate", "date", "started"):
        if resource.get(key):
            return resource[key][:10]
    return (resource.get("period") or {}).get("start", "")[:10]


def number(resource: dict) -> float | None:
    if "valueQuantity" in resource:
        return float(resource["valueQuantity"]["value"])
    match = re.match(r"\s*([\d.]+)", resource.get("valueString", ""))
    return float(match.group(1)) if match else None


def authored(resource: dict) -> bool:
    return "-bg-" not in resource["id"]


def of_type(resources: list[dict], kind: str) -> list[dict]:
    return [r for r in resources if r["resourceType"] == kind]


def results(resources: list[dict], name: str) -> dict[str, float]:
    """Return {date: value} for the Observations whose name starts with `name`."""
    return {day(r): number(r) for r in of_type(resources, "Observation") if text(r).startswith(name) and number(r) is not None}


def days_between(first: str, second: str) -> int:
    return (date.fromisoformat(second) - date.fromisoformat(first)).days


def note(resource: dict) -> str:
    return " ".join(n.get("text", "") for n in resource.get("note", []))


def dementia_starts(resources: list[dict]) -> dict[str, str]:
    """Return {medicine: first date} for the authored dementia medicines, read from the note when it has a date."""
    return {
        text(r): min(ISO.findall(note(r)) + [day(r)])
        for r in of_type(resources, "MedicationRequest")
        if authored(r) and DEMENTIA_DRUG.search(text(r))
    }


# Rules


def treatment_before_diagnostic_scan(case: dict, resources: list[dict]) -> list[str]:
    """NICE NG97 1.2.13: structural imaging supports the diagnosis, unless dementia is well established
    and the subtype is clear. NG97 1.5.5: treatment starts on specialist advice, after the diagnosis.
    So a scan done "for a dementia work-up" comes before the first dementia medicine."""
    scans = [day(r) for r in of_type(resources, "ImagingStudy") if DIAGNOSTIC_SCAN.search(r.get("description", ""))]
    if not scans:
        return []
    return [
        f"{medicine} starts {start}, before the diagnostic MRI of {min(scans)}"
        for medicine, start in dementia_starts(resources).items()
        if start < min(scans)
    ]


def titration_floor(medicine: str, start: date) -> date:
    """Return the first day on which the starting dose of a cholinesterase inhibitor may go up."""
    name = medicine.lower()
    if "donepezil" in name:
        year, month = (start.year + 1, 1) if start.month == 12 else (start.year, start.month + 1)
        return date(year, month, min(start.day, calendar.monthrange(year, month)[1]))
    return start + timedelta(days=14 if "rivastigmine" in name and "patch" not in name else 28)


def short_or_vague_titration(case: dict, resources: list[dict]) -> list[str]:
    """SmPC 4.2 of each cholinesterase inhibitor (CHOLINESTERASE_INHIBITOR). A step is read from the note of
    the order, or from a stopped order and the next order of the same medicine."""
    steps, messages, previous = [], [], {}
    orders = [r for r in of_type(resources, "MedicationRequest") if authored(r) and CHOLINESTERASE_INHIBITOR.search(text(r))]
    for r in sorted(orders, key=day):
        drug = CHOLINESTERASE_INHIBITOR.search(text(r)).group(0).lower()
        started = re.search(r"[Ss]tarted at [\d.]+ ?mg (?:on (\d{4}-\d\d-\d\d)|in ([A-Z][a-z]+ \d{4}))", note(r))
        increased = re.search(r"increased to [\d.]+ ?mg on (\d{4}-\d\d-\d\d)", note(r))
        if started and started.group(2):
            messages.append(f"{text(r)}: start date gives only a month ({started.group(2)})")
        elif started and increased:
            steps.append((text(r), started.group(1), increased.group(1)))
        elif re.search(r"[Ii]ncreased from", note(r)):
            first = re.search(r"started on (\d{4}-\d\d-\d\d)", note(r))
            if first or drug in previous:
                steps.append((text(r), first.group(1) if first else previous[drug], day(r)))
        previous[drug] = day(r)
    for medicine, first, increase in steps:
        floor = titration_floor(medicine, date.fromisoformat(first))
        if date.fromisoformat(increase) < floor:
            messages.append(f"{medicine}: starting dose from {first} went up on {increase}, before {floor}")
    return messages


def starting_dose_above_smpc(case: dict, resources: list[dict]) -> list[str]:
    """SmPC 4.2 starting doses (MAX_START_DOSE). The levothyroxine limit applies over 50 years."""
    messages = []
    for drug, limit in MAX_START_DOSE.items():
        orders = [i for i in case["record"] if i["type"] == "MedicationRequest" and drug in i["medication"].lower()]
        if not orders:
            continue
        first = min(orders, key=lambda i: str(i["date"]))
        dose = float(re.search(r"([\d.]+) (?:mg|micrograms)", first["medication"]).group(1))
        age = int(str(first["date"])[:4]) - int(case["patient"]["birth_year"])
        if dose > limit and (drug != "levothyroxine" or age > 50):
            messages.append(f"{first['medication']} as the starting dose on {first['date']} at age {age}")
    return messages


def late_antihypertensive_follow_up(case: dict, resources: list[dict]) -> list[str]:
    """Generator convention after an antihypertensive start or dose change (FOLLOW_UP_DAYS)."""
    messages = []
    for r in of_type(resources, "MedicationRequest"):
        if not (authored(r) and BP_DRUG.search(text(r))):
            continue
        for name in ["Blood pressure"] + (["Serum potassium"] if ACE_OR_ARB.search(text(r)) else []):
            limit = FOLLOW_UP_DAYS[name]
            if days_between(day(r), str(case["start_date"])) > limit and not any(
                0 < days_between(day(r), d) <= limit for d in results(resources, name)
            ):
                messages.append(f"{text(r)} from {day(r)}: no {name.lower()} in the next {limit} days")
    return messages


def antihypertensive_without_raised_bp(case: dict, resources: list[dict]) -> list[str]:
    """NICE NG136: a drug for stage 1 hypertension is for persistent stage 1, a clinic reading of 140/90 or
    higher, under 80 (1.4.10), or a clinic reading over 150/90 over 80 (1.4.13). Record logic for a first start more than a month after the diagnosis: a reading
    in the 3 months before the start must reach that level."""
    diagnoses = [str(i["date"]) for i in case["record"] if i["type"] == "Condition" and "hypertension" in i["code"].lower()]
    orders = [i for i in case["record"] if i["type"] == "MedicationRequest" and BP_DRUG.search(i["medication"])]
    if not diagnoses or not orders:
        return []
    first = min(orders, key=lambda i: str(i["date"]))
    start = str(first["date"])
    if OTHER_INDICATION.search(first.get("note") or "") or days_between(min(diagnoses), start) <= 30:
        return []
    limit = (150, 90) if int(start[:4]) - int(case["patient"]["birth_year"]) >= 80 else (140, 90)
    readings = [
        tuple(int(v) for v in re.findall(r"\d+", r["valueString"])[:2])
        for r in of_type(resources, "Observation")
        if text(r) == "Blood pressure" and 0 < days_between(day(r), start) <= 92
    ]
    if any(systolic > limit[0] or diastolic > limit[1] for systolic, diastolic in readings):
        return []
    return [f"{first['medication']} from {start}: no blood pressure above {limit[0]}/{limit[1]} in the 3 months before it"]


def statin_monitoring(case: dict, resources: list[dict]) -> list[str]:
    """NICE NG238 1.5.5, 1.11.1 and 1.11.2 (the consultations say CG67 and CG181 agreed): HDL (a full lipid
    profile) and ALT in the 3 months before the statin and 1 to 4 months after it (our margins); ALT at 12
    months, then not routinely. Three or more ALT results after the first 15 months show yearly ALT."""
    starts = sorted(day(r) for r in of_type(resources, "MedicationRequest") if authored(r) and "statin" in text(r).lower())
    if not starts:
        return []
    start, messages = starts[0], []
    for name in ("HDL cholesterol", "Alanine aminotransferase"):
        found = results(resources, name)
        if not any(0 <= days_between(d, start) <= 92 for d in found):
            messages.append(f"no {name} in the 3 months before the statin start {start}")
        if days_between(start, str(case["start_date"])) > 122 and not any(28 <= days_between(start, d) <= 122 for d in found):
            messages.append(f"no {name} 1 to 4 months after the statin start {start}")
    late = [d for d in results(resources, "Alanine aminotransferase") if days_between(start, d) > MAX_MONITORING_GAP_DAYS]
    if len(late) >= 3:
        messages.append(f"routine ALT after the first year of the statin: {len(late)} results")
    return messages


def diagnosis_after_treatment(case: dict, resources: list[dict]) -> list[str]:
    """NICE NG97 1.5.5: a dementia medicine starts after a specialist diagnosis, so the record dates the
    diagnosis on or before the first dose."""
    starts = dementia_starts(resources)
    if not starts:
        return []
    first = min(starts.values())
    return [
        f"dementia diagnosis recorded {day(r)}, after treatment started {first}"
        for r in of_type(resources, "Condition")
        if r["id"].endswith("condition-cognitive") and day(r) > first
    ]


def creatinine_disagrees_with_egfr(case: dict, resources: list[dict]) -> list[str]:
    """The reported eGFR is the value that the named equation gives for the creatinine of the same sample."""
    patient = of_type(resources, "Patient")[0]
    birth_year, female = int(patient["birthDate"][:4]), patient["gender"] == "female"
    creatinine = results(resources, "Serum creatinine")
    messages = []
    for r in of_type(resources, "Observation"):
        name, when, reported = text(r), day(r), number(r)
        if not name.startswith("Estimated glomerular filtration rate"):
            continue
        equation = next((e for e in EQUATIONS if f"({e})" in name), None)
        if equation is None:
            messages.append(f"{when}: eGFR names no equation: {name}")
        elif equation == "CKD-EPI" and when < CKD_EPI_PUBLISHED:
            messages.append(f"{when}: CKD-EPI eGFR before the equation was published")
        elif when in creatinine:
            expected = EQUATIONS[equation](creatinine[when], int(when[:4]) - birth_year, female)
            if abs(expected - reported) > EGFR_TOLERANCE * reported:
                messages.append(f"{when}: creatinine {creatinine[when]:g} gives {equation} eGFR {expected:.0f}, record says {reported:g}")
    return messages


def monitoring_gap(case: dict, resources: list[dict]) -> list[str]:
    """NICE annual monitoring (MONITORING), with the overdue margin MAX_MONITORING_GAP_DAYS."""
    since = {
        str(item.get("medication") or item.get("code")).lower(): str(item["date"])
        for item in case["record"]
        if item["type"] in ("Condition", "MedicationRequest") and item.get("status", "active") == "active"
    }
    messages = []
    for name, pattern in MONITORING.items():
        starts = [d for need, d in since.items() if re.search(pattern, need)]
        if not starts:
            continue
        done = {day(r) for r in resources if r["resourceType"] in ("Observation", "Encounter") and text(r).startswith(name)}
        dates = sorted(d for d in done if d >= min(starts))
        for first, second in zip([min(starts)] + dates, dates + [str(case["start_date"])]):
            if days_between(first, second) > MAX_MONITORING_GAP_DAYS:
                messages.append(f"{name}: none from {first} to {second} ({days_between(first, second) // 30} months)")
    return messages


def antibiotic_for_viral_infection(case: dict, resources: list[dict]) -> list[str]:
    """Record logic, with NICE NG79 and Pouwels 2018: a same-day antibiotic contradicts a viral diagnosis code."""
    viral = {day(r): text(r) for r in of_type(resources, "Condition") if "viral" in text(r).lower()}
    return [
        f"{day(r)}: {text(r)} for {viral[day(r)]}"
        for r in of_type(resources, "MedicationRequest")
        if ANTIBIOTIC.search(text(r)) and day(r) in viral
    ]


# NICE NG79 table 1 (published 27 October 2017, NG79_PUBLISHED): antibiotic, dose and course length for
# adults with acute sinusitis (https://www.nice.org.uk/guidance/ng79/chapter/Recommendations).
NG79_ADULT_COURSES = re.compile(
    r"Phenoxymethylpenicillin.*500 mg four times daily for 5 days"
    r"|Co-amoxiclav 500 mg/125 mg.*three times daily for 5 days"
    r"|Doxycycline.*200 mg on the first day, then 100 mg daily for 4 days"
    r"|Clarithromycin.*500 mg twice daily for 5 days"
    r"|Erythromycin",
    re.I,
)


def sinusitis_antibiotic_off_guideline(case: dict, resources: list[dict]) -> list[str]:
    """NICE NG79 table 1: from its publication, an antibiotic for adult sinusitis is one of its courses."""
    sinusitis = {day(r) for r in of_type(resources, "Condition") if "sinusitis" in text(r).lower()}
    messages = []
    for r in of_type(resources, "MedicationRequest"):
        course = f"{text(r)} {' '.join(d.get('text', '') for d in r.get('dosageInstruction', []))}"
        if ANTIBIOTIC.search(course) and day(r) in sinusitis and day(r) >= NG79_PUBLISHED \
                and not NG79_ADULT_COURSES.search(course):
            messages.append(f"{day(r)}: {course} for sinusitis is not an NG79 course")
    return messages


def blood_count_indices(case: dict, resources: list[dict]) -> list[str]:
    """Definition of the red cell indices: MCHC = Hb / Hct, MCV = Hct / RBC, MCH = Hb / RBC (Hb in g/L, Hct in L/L)."""
    names = ("Haemoglobin", "Haematocrit", "Red blood cell count", "Mean cell volume", "Mean cell haemoglobin",
             "Mean cell haemoglobin concentration")
    # Exact names: "Haemoglobin" is also the start of "Haemoglobin A1c (IFCC)".
    hb, hct, rbc, mcv, mch, mchc = (
        {day(r): number(r) for r in of_type(resources, "Observation") if text(r) == name} for name in names
    )
    checks = [
        ("MCHC", mchc, lambda d: hb[d] / hct[d], (hb, hct)),
        ("MCV", mcv, lambda d: hct[d] / rbc[d] * 1000, (hct, rbc)),
        ("MCH", mch, lambda d: hb[d] / rbc[d], (hb, rbc)),
    ]
    messages = []
    for index, reported, derive, inputs in checks:
        for when in sorted(set(reported).intersection(*inputs)):
            expected = derive(when)
            if abs(expected - reported[when]) > INDEX_TOLERANCE * reported[when]:
                messages.append(f"{when}: {index} from the other values is {expected:.1f}, record says {reported[when]:g}")
    return messages


def unit_medicine_dates(case: dict, resources: list[dict]) -> list[str]:
    """Record logic: a unit that cites only a medicine order uses the dates of that order.

    Dates on or after the story start say when the statement holds ("Active at ..."), so they are allowed.
    """
    orders = {f"MedicationRequest/{item['id']}": item for item in case["record"] if item["type"] == "MedicationRequest"}
    messages = []
    for unit in case.get("units", []):
        sources = {anchor["source"] for anchor in unit.get("anchors", [])}
        if not sources or not sources <= set(orders):
            continue
        allowed = {d for s in sources for d in [str(orders[s].get("date"))] + ISO.findall(str(orders[s].get("note", "")))}
        stated = ISO.findall(f"{unit.get('content', '')} {unit.get('event_time', '')}")
        messages += [
            f"unit {unit['id']}: date {d} is not in the medicine order"
            for d in stated
            if d not in allowed and d < str(case["start_date"])
        ]
    return messages


def routine_care_on_bank_holiday(case: dict, resources: list[dict]) -> list[str]:
    """GP core hours exclude Good Friday, Christmas Day and bank holidays (GMS Contracts Regulations 2015,
    regulation 3; see uk_calendar.gp_closed). So no repeat issue, laboratory test, vaccination, GP
    consultation or planned visit falls on a weekday when the practice is closed. Every authored clinic visit and every authored
    prescription outside a hospital stay are planned care too. Weekends are allowed: practices offer
    evening and Saturday appointments (NHS England enhanced access, from October 2022)."""
    stays = [(r["period"]["start"][:10], r["period"].get("end", r["period"]["start"])[:10]) for r in resources
             if r["resourceType"] == "Encounter" and r.get("class", {}).get("code") == "IMP"]
    routine = []
    for r in resources:
        kind = r["resourceType"]
        category = " ".join(c.get("text", "") for c in r.get("category", []))
        in_hospital = any(start <= (day(r) or "") <= end for start, end in stays)
        planned_visit = re.search(r"review|general examination|check up|consultation", text(r), re.I) \
            or (authored(r) and r.get("class", {}).get("code") == "AMB")
        prescribed = "Repeat" in category or (authored(r) and not in_hospital)
        if (kind == "MedicationRequest" and prescribed) or (kind == "Observation" and "laboratory" in category) \
                or (kind == "Encounter" and planned_visit) or (kind == "Procedure" and "vaccination" in text(r)):
            routine.append(r)
    return [
        f"{day(r)}: {text(r)} on a weekday bank holiday"
        for r in routine
        if day(r) and date.fromisoformat(day(r)).weekday() < 5 and gp_closed(date.fromisoformat(day(r)))
    ]


def future_record_entries(case: dict, resources: list[dict]) -> list[str]:
    """Record logic: at the story start the record holds only past events and planned appointments."""
    start = str(case["start_date"])
    return [
        f"{r['resourceType']} {r['id']} is dated {day(r)}, after the story starts on {start}, and is not planned"
        for r in resources
        if authored(r) and day(r) > start and r.get("status") not in ("planned", "booked")
    ]


RULES = [
    treatment_before_diagnostic_scan,
    short_or_vague_titration,
    starting_dose_above_smpc,
    late_antihypertensive_follow_up,
    antihypertensive_without_raised_bp,
    statin_monitoring,
    diagnosis_after_treatment,
    creatinine_disagrees_with_egfr,
    monitoring_gap,
    antibiotic_for_viral_infection,
    sinusitis_antibiotic_off_guideline,
    blood_count_indices,
    unit_medicine_dates,
    routine_care_on_bank_holiday,
    future_record_entries,
]


def main(paths: list[str]) -> int:
    files = [Path(p) for p in paths] or sorted(CASES.glob("*.yaml"))
    total = 0
    for path in files:
        case, resources = load(path)
        findings = [(rule.__name__, message) for rule in RULES for message in rule(case, resources)]
        total += len(findings)
        for name, message in findings:
            print(f"{case['id']}: [{name}] {message}")
    print(f"{total} findings in {len(files)} cases")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
