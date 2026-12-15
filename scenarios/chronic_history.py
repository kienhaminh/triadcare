"""Write the long-term care history of the authored chronic conditions and repeat medicines.

The authored case record lists the active conditions and long-term medicines. A real UK
primary care record also holds their history: the first presentation, the annual reviews,
the monitoring blood tests, and the repeat prescription issues. This module writes that
history from the authored record, so it always agrees with the record:

- Each year, a long-term conditions review falls on a weekday near the anniversary of the
  baseline assessment, and from the baseline year REVIEW_LEAD_DAYS before it. When that review
  comes more than a year after the first diagnosis, one more review falls in the year of the
  diagnosis (NICE NG136 1.4.24: an annual review), if its blood tests come after the follow-up
  tests of the diagnosis. The blood tests of a review are taken 10 to REVIEW_BLOODS_DAYS days
  before it. They follow the NICE monitoring for each condition and for each medicine started
  before them (renal function for hypertension, ACE inhibitors and metformin; lipids for statins;
  HbA1c for diabetes; TSH for levothyroxine).
- Each long-term medicine has a repeat issue about every REPEAT_DAYS (or less often when it is
  taken only when needed or once a week), up to the day before the story starts.
- Hypertension has its diagnosis tests (_hypertension_workup). Without a drug at the diagnosis,
  it is stage 1 with lifestyle advice, and a later start follows raised readings. Each
  antihypertensive start or dose change has a blood pressure check (_antihypertensive_follow_up).
  A beta-blocker for palpitations has an ECG, blood tests and an ambulatory ECG before it.
- A statin start has a full lipid profile and ALT before it and STATIN_RETEST_DAYS after it, and
  an ALT at 12 months (_statin_monitoring). A levothyroxine dose change has a TSH 8 weeks after it.
- Values are in UK units and stay in the range expected on treatment. Serum creatinine agrees
  with the eGFR through the equation that the laboratory used on that date (see egfr_equation).
- The dementia diagnosis has its work-up (_dementia_workup): a GP consultation for memory problems,
  the blood tests of the dementia screen before the brain scan, and a pulse, a blood pressure and
  a weight at the memory clinic diagnosis, before the cholinesterase inhibitor starts. A statin start
  has a blood pressure and a weight before it (NICE NG238 1.5.5).
- After the work-up: the pulse checks of a cholinesterase inhibitor (_cholinesterase_pulses), an ECG, a
  pulse and a blood pressure at an antipsychotic start, the urine albumin and the weight of each diabetes
  review, and the 4-weekly issues of a nightly controlled hypnotic.
- A review has no lipid profile near the 3-month retest of a new statin (_review).
- When the authored record holds an eGFR, the generated renal blood tests end REVIEW_CYCLE_DAYS
  before the first authored eGFR: the authored result is the test of that review cycle. Each
  review keeps its blood pressure, also near an authored blood pressure.

The reviews continue up to the last authored visit before the story, and the repeat issues and
the monitoring after a start up to the day before the story starts, because the patient keeps
attending the practice. The rest of the history ends at history_end, GAP_DAYS before the baseline
assessment. A random generator seeded by the case ID makes every build the same. New random draws
go after all earlier ones, so that a change does not move the values that the units cite.
The resource IDs contain "-bg-", like the Synthea background, so the review site labels them as
background history. The work-up and the monitoring after it have their own ID series ("-bg-d"), so they do
not move the IDs ("-bg-h") of the earlier history.
"""

from __future__ import annotations

import json
import math
import random
import re
import zlib
from datetime import date, timedelta
from pathlib import Path

from synthea_background import (
    PLATELETS, UK_COUNTS, UK_HAEMATOCRIT, UK_HAEMOGLOBIN, UK_MCH, UK_MCHC, WHITE_CELLS, YEARS_OF_HISTORY, history_end,
)
from uk_calendar import open_day

REVIEW_BLOODS_DAYS = 21
REVIEW_CYCLE_DAYS = 180
STATIN_RETEST_DAYS = 91
# From the baseline year, the practice review comes this many days before the memory clinic date of
# the same year (our choice), not in the week after the clinic visit.
REVIEW_LEAD_DAYS = 14
# UK laboratories reported eGFR with the MDRD equation until NICE CG182 (July 2014) recommended
# CKD-EPI; NICE NG203 and the UK Kidney Association keep CKD-EPI 2009 without the ethnicity factor
# (https://ukkidney.org/sites/default/files/UKKA%20Website%20-%20UKKA%20Safety%20Alert%20eGFR%202023_0.pdf).
# This record's laboratory changes equation at the start of the year after CG182.
CKD_EPI_FROM = date(2015, 1, 1)
REPEAT_DAYS = 56
WHEN_NEEDED_DAYS = 112
WEEKLY_DAYS = 84
# Scenario medicines: the authored record and the story hold their whole history.
NO_ISSUE_HISTORY = re.compile(
    r"donepezil|memantine|rivastigmine|galantamine|quetiapine|lorazepam|sertraline|nitrofurantoin", re.I
)
# The continuous ones among them also get repeat issues, as a GP record shows. Their issues come last, so the
# random values of the earlier history stay the same. As-needed and short-course medicines get none.
CONTINUOUS_SCENARIO_MEDICINE = re.compile(r"donepezil|memantine|rivastigmine|galantamine|sertraline", re.I)
REVIEWED = re.compile(r"hypertension|angina|heart failure|diabetes|hypothyroid|cholesterol|kidney", re.I)
# NICE CG127 (24 August 2011) confirmed hypertension with ambulatory monitoring (ABPM). Before it, the
# diagnosis used repeated clinic readings (NICE CG34, 2006, as the consultations describe it; we did not read
# CG34).
CG127_PUBLISHED = date(2011, 8, 24)
# Antihypertensives. A start or a dose change has a blood pressure check about 4 weeks later (SPS gives 1 month
# for ACE inhibitors and ARBs; for the other drugs it is our choice; see check_plausibility.FOLLOW_UP_DAYS).
BP_DRUG = re.compile(
    r"amlodipine|felodipine|nifedipine|lisinopril|perindopril|ramipril|losartan|candesartan|indapamide|"
    r"bendroflumethiazide|bisoprolol|metoprolol|atenolol|doxazosin", re.I,
)
# A note that names another reason for one of these drugs: then it is not a start for hypertension.
OTHER_INDICATION = re.compile(r"angina|palpitation", re.I)
# The dementia work-up. The NHS page "Tests for diagnosing dementia" lists the blood tests that the GP arranges:
# liver function, kidney function, thyroid function, HbA1c, and vitamin B12 and folate
# (https://www.nhs.uk/conditions/dementia/symptoms-and-diagnosis/tests/). NICE NG97 1.2.2 asks for "appropriate
# blood and urine tests to exclude reversible causes" and gives no list. The GP adds the missing tests to the
# last blood test of the SCREEN_WINDOW_DAYS before the diagnosis that comes a week or more before the brain scan, or
# takes them 5 to 10 weeks before the scan (our choice). The GP consultation is 5 to 10 days before the bloods.
SCREEN_WINDOW_DAYS = 120
# SPS "Acetylcholinesterase inhibitors monitoring" asks for a pulse, electrolytes, body weight and liver function
# tests before the start (https://www.sps.nhs.uk/monitorings/acetylcholinesterase-inhibitors-monitoring/). The
# memory clinic records the pulse, the blood pressure (NG97 1.2.2: a physical examination) and the weight at the
# diagnosis visit, which is on or before the start. NICE NG238 1.5.5: the assessment before a statin starts
# includes the blood pressure and the BMI. Values stay inside the reference ranges of the Newcastle Hospitals
# Laboratories test directory (read on 2026-12-11), except the HbA1c on treatment for diabetes; the means and
# spreads are our choice. Newcastle gives no TSH
# range, so the TSH uses the bounds of the review TSH.
# The scored units of this case rest on a record with no body weight (memantine dosing by creatinine clearance).
NO_WEIGHT = {"pill_organizer_error"}
RATE_LIMITING = re.compile(r"bisoprolol|metoprolol|atenolol|propranolol|diltiazem|verapamil|digoxin", re.I)
# The NHS page above is for England. The dementia pathway of NHS Dumfries and Galloway (Scotland) also lists a full
# blood count (FBC), calcium and CRP (https://rightdecisions.scot.nhs.uk/nhs-dumfries-galloway-refhelp/mental-health/
# dementia-diagnosis-pathway/, read on 2026-12-11). The screen follows this fuller list (our choice). The FBC keeps the
# ranges of the Synthea background; the MCV stays inside 80 to 100 fL (Gloucestershire Hospitals haematology
# reference ranges).
MCV_RANGE = (80.0, 100.0)
# SPS asks for a pulse monthly after a cholinesterase inhibitor starts or its dose changes, and every 6 months once
# the dose is stable (page above). A start date is in the order or in its note ("Started at 5 mg on ...").
CHOLINESTERASE = re.compile(r"donepezil|rivastigmine|galantamine", re.I)
STARTED_ON = re.compile(r"started (?:at [\d.]+ mg(?:/24 h)? )?on (\d{4}-\d{2}-\d{2})", re.I)
STABLE_PULSE_DAYS = 182
# SPS "Commonly used medicines associated with QT interval prolongation": a baseline ECG before quetiapine and other
# moderate or high QT-effect antipsychotics (https://sps.nhs.uk/articles/commonly-used-medicines-associated-with-qt-
# interval-prolongation/). The pulse and the blood pressure at the same visit are our choice.
ANTIPSYCHOTIC = re.compile(r"quetiapine|risperidone|haloperidol|olanzapine|aripiprazole", re.I)
# NICE QS209 statement 6: the annual care processes of diabetes include the urine albumin and the BMI.
# Lorazepam and the other hypnotics are Schedule 4 controlled drugs; DHSC guidance limits a controlled drug
# prescription to 30 days of treatment, so a nightly dose has an issue every CONTROLLED_DAYS.
CONTROLLED = re.compile(r"lorazepam|diazepam|temazepam|zopiclone|zolpidem", re.I)
CONTROLLED_DAYS = 28
BACKGROUND = Path(__file__).resolve().parent / "fixtures" / "background"
SYNTHETIC_TAG = {
    "system": "https://triadcare.local/fhir/CodeSystem/data-classification",
    "code": "synthetic-scenario",
}


def _day(value: str) -> date:
    return date.fromisoformat(value[:10])


def mdrd_175(creatinine_umol: float, age: int, female: bool) -> float:
    """Return eGFR (mL/min/1.73 m2) from the 4-variable MDRD equation for IDMS-traceable creatinine
    (Levey 2006, https://doi.org/10.7326/0003-4819-145-4-200608150-00004), without the race factor."""
    egfr = 175 * (creatinine_umol / 88.4) ** -1.154 * age**-0.203
    return egfr * 0.742 if female else egfr


def ckd_epi_2009(creatinine_umol: float, age: int, female: bool) -> float:
    """Return eGFR (mL/min/1.73 m2) from the CKD-EPI 2009 creatinine equation without the race factor
    (Levey 2009, https://doi.org/10.7326/0003-4819-150-9-200905050-00006)."""
    kappa, alpha = (0.7, -0.329) if female else (0.9, -0.411)
    ratio = creatinine_umol / 88.4 / kappa
    egfr = 141 * min(ratio, 1) ** alpha * max(ratio, 1) ** -1.209 * 0.993**age
    return egfr * 1.018 if female else egfr


def egfr_equation(day: date) -> tuple[str, object]:
    """Return the name and the function of the eGFR equation that the laboratory used on that day."""
    return ("CKD-EPI", ckd_epi_2009) if day >= CKD_EPI_FROM else ("MDRD", mdrd_175)


def creatinine_for_egfr(egfr: float, day: date, age: int, female: bool) -> int:
    """Return the whole-number serum creatinine (umol/L) that gives this eGFR on that day."""
    equation = egfr_equation(day)[1]
    return min(range(30, 600), key=lambda creatinine: abs(equation(creatinine, age, female) - egfr))


class History:
    """Collect the history resources of one case."""

    def __init__(self, case: dict) -> None:
        self.case = case
        self.rng = random.Random(zlib.crc32(case["id"].encode()))
        self.end = history_end(case)
        self.issue_end = _day(str(case["start_date"])) - timedelta(days=1)
        self.start = date(self.end.year - YEARS_OF_HISTORY, self.end.month, 1)
        self.resources: list[tuple[date, dict]] = []
        # Lipid tests that get HDL and triglycerides at the end of the history: (day, total, LDL or None).
        self.lipids_to_complete: list[tuple[date, float, float | None]] = []
        self.cutoff = {}  # result kind -> first authored date of that kind
        for item in case["record"]:
            if item["type"] == "Observation" and "glomerular" in item["code"].lower():
                self.cutoff["glomerular"] = min(self.cutoff.get("glomerular", date.max), _day(item["date"]))

    def add(self, day: date, resource: dict, kind: str = "", until: date | None = None) -> None:
        """Keep the resource if its day is inside the history and before the authored results of its kind."""
        authored = self.cutoff.get(kind, date.max)
        if self.start <= day <= (until or self.end) and day < authored - timedelta(days=REVIEW_CYCLE_DAYS):
            self.resources.append((day, resource))

    def weekday(self, day: date, jitter: int = 0) -> date:
        """Return the day moved by up to jitter days, then moved on to the next day the practice is open."""
        return open_day(day + timedelta(days=self.rng.randint(-jitter, jitter)))

    def result(self, day: date, text: str, value: float, unit: str, kind: str = "", category: str = "laboratory",
               until: date | None = None, ucum: str = ""):
        day = open_day(day)
        self.add(day, {
            "resourceType": "Observation", "status": "final", "category": [{"text": category}],
            "code": {"text": text}, "effectiveDateTime": day.isoformat(),
            "valueQuantity": {"value": value, "unit": unit, "system": "http://unitsofmeasure.org", "code": ucum or unit},
        }, kind, until)

    def finding(self, day: date, text: str, value: str, category: str = "exam", until: date | None = None) -> None:
        day = open_day(day)
        self.add(day, {
            "resourceType": "Observation", "status": "final", "category": [{"text": category}],
            "code": {"text": text}, "effectiveDateTime": day.isoformat(), "valueString": value,
        }, until=until)

    def blood_pressure(self, day: date, systolic: int, diastolic: int, until: date | None = None) -> None:
        self.finding(day, "Blood pressure", f"{systolic}/{diastolic} mmHg seated", "vital-signs", until)

    def procedure(self, day: date, text: str) -> None:
        day = open_day(day)
        self.add(day, {"resourceType": "Procedure", "status": "completed", "code": {"text": text},
                       "performedDateTime": day.isoformat()})

    def encounter(self, day: date, kind: str, reasons: list[str], until: date | None = None) -> None:
        day = open_day(day)
        self.add(day, {
            "resourceType": "Encounter", "status": "finished", "class": {"code": "AMB", "display": "ambulatory"},
            "type": [{"text": kind}], "reasonCode": [{"text": r} for r in reasons],
            "period": {"start": day.isoformat(), "end": day.isoformat()},
        }, until=until)

    def issue(self, day: date, item: dict) -> None:
        day = open_day(day)
        self.add(day, {
            "resourceType": "MedicationRequest", "status": "completed", "intent": "order",
            "category": [{"text": "Repeat prescription issue"}],
            "courseOfTherapyType": {"text": "Continuous long-term therapy"},
            "medicationCodeableConcept": {"text": item["medication"]},
            "dosageInstruction": [{"text": item["dosage"]}], "authoredOn": day.isoformat(),
        }, until=self.issue_end)

    def gauss(self, mean: float, sd: float, low: float, high: float, decimals: int = 1) -> float:
        value = min(high, max(low, self.rng.gauss(mean, sd)))
        return round(value, decimals) if decimals else round(value)


def _conditions(case: dict) -> list[tuple[str, date]]:
    return [(i["code"], _day(i["date"])) for i in case["record"] if i["type"] == "Condition" and i["status"] == "active"]


def _medicines(case: dict) -> list[dict]:
    return [i for i in case["record"] if i["type"] == "MedicationRequest" and i["status"] in {"active", "stopped"}]


def _issue_history(h: History, medicines: list[dict], step_days: int = 0) -> None:
    """Write the repeat issues of each long-term medicine, order by order, every step_days when it is given."""
    groups: dict[str, list[dict]] = {}
    for item in medicines:
        groups.setdefault(item["medication"].split()[0].lower(), []).append(item)
    for orders in groups.values():
        orders = sorted(orders, key=lambda i: i["date"])
        for index, item in enumerate(orders):
            stop = _day(orders[index + 1]["date"]) if index + 1 < len(orders) else h.issue_end + timedelta(days=1)
            dosage = item["dosage"].lower()
            step = step_days or (WHEN_NEEDED_DAYS if "when needed" in dosage else WEEKLY_DAYS if "weekly" in dosage
                                 else REPEAT_DAYS)
            day = _day(item["date"]) + timedelta(days=step)
            while day < stop:
                h.issue(h.weekday(day), item)
                day += timedelta(days=step + h.rng.randint(-4, 4))


def _first_presentation(h: History, condition: str, onset: date, male: bool) -> None:
    """Write the tests and referrals that confirm each condition at its onset."""
    name = condition.lower()
    h.encounter(onset, "GP consultation", [condition])
    if "hypertension" in name:
        if onset >= CG127_PUBLISHED:
            h.procedure(onset - timedelta(days=14), "Ambulatory blood pressure monitoring")
        # Clinic stage 1 is 140/90 to 159/99 and stage 2 from 160/100 (NICE NG136, terms used). A drug at the
        # diagnosis follows stage 2 (NG136 1.4.9). Without one, stage 1 and lifestyle advice (1.4.1, our choice).
        stage_1 = _stage_1(h.case, onset)
        h.blood_pressure(onset - timedelta(days=21),
                         h.gauss(150, 4, 142, 158, 0) if stage_1 else h.gauss(166, 5, 160, 178, 0),
                         h.gauss(88, 3, 82, 96, 0) if stage_1 else h.gauss(96, 4, 88, 106, 0))
    if "cholesterol" in name:
        total = h.gauss(6.9, 0.3, 6.2, 7.8)
        h.result(onset - timedelta(days=7), "Total cholesterol", total, "mmol/L")
        h.lipids_to_complete.append((onset - timedelta(days=7), total, h.gauss(4.6, 0.3, 4.0, 5.4)))
        h.result(onset - timedelta(days=7), "Alanine aminotransferase", h.gauss(22, 5, 12, 34, 0), "U/L")
        # The retest on treatment follows the statin start, which can come years after the diagnosis.
        total, alt = h.gauss(4.3, 0.3, 3.6, 5.0), h.gauss(25, 5, 12, 36, 0)
        statin = _statin_start(h.case)
        if statin:
            _statin_retest(h, statin, total, alt)
    if "hypothyroid" in name:
        h.result(onset - timedelta(days=7), "Thyroid stimulating hormone", h.gauss(11.5, 1.5, 8.5, 15), "mU/L")
        h.result(onset - timedelta(days=7), "Free thyroxine", h.gauss(10.2, 0.6, 9.0, 11.5), "pmol/L")
        # BTA 2015 (https://doi.org/10.1111/cen.12824): TSH 6 to 8 weeks after a start or a dose change, with a
        # typical reference range of 0.4-4.0 mU/L. A raised TSH comes before a dose increase; otherwise the TSH is
        # in range. Once the dose is stable, the 2006 UK guideline for thyroid function tests asks for a yearly TSH.
        steps = _levothyroxine_steps(h.case)
        increase = steps[1] if len(steps) > 1 else None
        day = increase - timedelta(days=7) if increase else onset + timedelta(days=56)
        h.result(day, "Thyroid stimulating hormone",
                 h.gauss(6.5, 0.8, 5.0, 8.0) if increase else h.gauss(3.0, 0.5, 2.0, 4.0), "mU/L")
    if "diabetes" in name:
        h.result(onset - timedelta(days=21), "Haemoglobin A1c (IFCC)", h.gauss(54, 2, 49, 60, 0), "mmol/mol")
        h.result(onset - timedelta(days=7), "Haemoglobin A1c (IFCC)", h.gauss(55, 2, 49, 61, 0), "mmol/mol")
    if "osteoporosis" in name:
        h.procedure(onset - timedelta(days=14), "DXA scan of lumbar spine and hip")
        h.result(onset - timedelta(days=14), "Lumbar spine T-score", h.gauss(-2.8, 0.2, -3.3, -2.5), "{T-score}",
                 category="imaging")
        h.result(onset - timedelta(days=14), "Total hip T-score", h.gauss(-2.2, 0.2, -2.6, -1.8), "{T-score}",
                 category="imaging")
        h.result(onset - timedelta(days=7), "Adjusted calcium", h.gauss(2.35, 0.05, 2.25, 2.48, 2), "mmol/L")
        h.result(onset - timedelta(days=7), "Serum 25-hydroxyvitamin D", h.gauss(38, 6, 26, 49, 0), "nmol/L")
    if "osteoarthritis" in name:
        h.procedure(onset - timedelta(days=10), "Plain X-ray of both knees")
    if "hearing" in name:
        h.procedure(onset, "Referral to audiology")
        h.procedure(onset + timedelta(days=49), "Audiology assessment")
        h.procedure(onset + timedelta(days=77), "Bilateral hearing aids fitted")


def _statin_start(case: dict) -> date | None:
    starts = [_day(str(i["date"])) for i in case["record"]
              if i["type"] == "MedicationRequest" and "statin" in i["medication"].lower()]
    return min(starts, default=None)


def _statin_retest(h: History, start: date, total: float, alt: float) -> None:
    """Write the lipid and ALT retest 3 months after the statin starts (NICE NG238 1.11.1). HDL, triglycerides
    and LDL come at the end of the history, so the random stream stays the same."""
    day = start + timedelta(days=STATIN_RETEST_DAYS)
    h.result(day, "Total cholesterol", total, "mmol/L")
    h.lipids_to_complete.append((day, total, None))
    h.result(day, "Alanine aminotransferase", alt, "U/L")


def _levothyroxine_steps(case: dict) -> list[date]:
    """Return the start dates of the authored levothyroxine orders, oldest first."""
    return sorted(_day(str(i["date"])) for i in case["record"]
                  if i["type"] == "MedicationRequest" and "levothyroxine" in i["medication"].lower())


def _bp_orders(case: dict) -> list[dict]:
    """Return the authored antihypertensive orders, oldest first."""
    orders = [i for i in case["record"] if i["type"] == "MedicationRequest" and BP_DRUG.search(i["medication"])]
    return sorted(orders, key=lambda i: str(i["date"]))


def _for_hypertension(order: dict) -> bool:
    return not OTHER_INDICATION.search(order.get("note") or "")


def _stage_1(case: dict, onset: date) -> bool:
    """Return True when no antihypertensive starts in the month after the diagnosis of hypertension."""
    starts = [_day(str(i["date"])) for i in _bp_orders(case) if _for_hypertension(i)]
    return not any(onset <= start <= onset + timedelta(days=30) for start in starts)


def _annual_reviews(h: History, conditions: list[tuple[str, date]], medicines: list[dict], male: bool) -> dict | None:
    """Write one long-term conditions review each year up to history_end. Return the review plan."""
    baseline = _day(str(h.case["baseline"]["date"]))
    if not any(REVIEWED.search(c) for c, _ in conditions) and not medicines:
        return None
    first = min(d for _, d in conditions) if conditions else h.start
    egfr_last = next(
        (float(i["value"].split()[0]) + 3 for i in h.case["record"]
         if i["type"] == "Observation" and "glomerular" in i["code"].lower()), None,
    )
    egfr_slope = 3.0 if egfr_last else 0.7  # an authored low eGFR: below 60 only in the last two years
    egfr_last = egfr_last or h.gauss(70, 4, 62, 78, 0)
    lipids = (h.gauss(2.0, 0.2, 1.5, 2.5), h.gauss(1.2 if male else 1.5, 0.1, 0.9, 1.9))  # LDL, HDL on a statin
    reviews = [(year, h.weekday(date(year, baseline.month, min(baseline.day, 28)), jitter=7))
               for year in range(first.year + 1, h.end.year + 1)]
    reviews = [(year, review) for year, review in reviews if first < review <= h.end]
    plan = {
        "baseline": baseline, "first": first, "conditions": conditions, "medicines": medicines, "male": male,
        "egfr_last": egfr_last, "egfr_slope": egfr_slope, "lipids": lipids, "bloods": [],
        "last_year": max((year for year, _ in reviews), default=h.end.year),
        "next_year": max((year for year, _ in reviews), default=first.year) + 1,
    }
    for year, review in reviews:
        _review(h, year, review, plan)
    return plan


def _later_reviews(h: History, plan: dict | None) -> None:
    """Write the reviews after history_end, up to the last authored visit before the story.

    Each review comes REVIEW_LEAD_DAYS before the memory clinic date of its year. No generated visit
    falls between the last authored visit and the story. The reviews come after all other history,
    so the random values of the earlier history stay the same.
    """
    if plan is None:
        return
    history_end, h.end = h.end, h.issue_end
    baseline = plan["baseline"]
    visits = [_day(str(i["date"])) for i in h.case["record"] if i["type"] == "Encounter"]
    last_visit = max([d for d in visits if d <= h.issue_end] + [baseline])
    for year in range(plan["next_year"], h.issue_end.year + 1):
        clinic = date(year, baseline.month, min(baseline.day, 28))
        review = h.weekday(clinic - timedelta(days=REVIEW_LEAD_DAYS), jitter=7)
        if history_end < review <= min(h.issue_end, last_visit):
            _review(h, year, review, plan)


def _first_year_review(h: History, plan: dict | None) -> None:
    """Write a review in the year of the first diagnosis when the next yearly review comes more than a
    year after the diagnosis, and when the blood tests of the review come after the follow-up tests of
    the diagnosis. NICE NG136 1.4.24 (a recommendation from 2004) asks for an annual review of
    hypertension; we use the same yearly cycle for the other long-term conditions. The review comes
    after all other history, so the random values of the earlier history stay the same.
    """
    if plan is None:
        return
    first, baseline = plan["first"], plan["baseline"]
    review = date(first.year, baseline.month, min(baseline.day, 28))
    late = date(first.year + 1, baseline.month, min(baseline.day, 28)) - first > timedelta(days=365)
    # The follow-up tests of the diagnosis (TSH at 8 weeks, cholesterol 3 months after a statin) come
    # first. The blood tests of the review come up to REVIEW_BLOODS_DAYS before it, and it moves up to 7 days.
    follow_up = [day for day, r in h.resources if r["resourceType"] == "Observation"
                 and first < day <= first + timedelta(days=STATIN_RETEST_DAYS + 7)]
    if late and review - max(follow_up, default=first) > timedelta(days=REVIEW_BLOODS_DAYS + 7):
        _review(h, first.year, h.weekday(review, jitter=7), plan)


def _review(h: History, year: int, review: date, plan: dict) -> None:
    """Write one long-term conditions review and the monitoring tests that it needs."""
    bloods = h.weekday(review - timedelta(days=h.rng.randint(10, REVIEW_BLOODS_DAYS)))
    active = [c for c, d in plan["conditions"] if d < review]
    names = [i["medication"].lower() for i in plan["medicines"] if _day(i["date"]) < review]
    if not names and not any(REVIEWED.search(c) for c in active):
        return
    plan["bloods"].append(bloods)
    text = " ".join(active).lower() + " " + " ".join(names)
    if any(REVIEWED.search(c) for c in active):
        h.encounter(review, "Long-term conditions annual review", [c for c in active if REVIEWED.search(c)])
    if names:
        h.procedure(review, "Medication review")
    if re.search(r"hypertension|angina|heart failure|diabetes", text):
        if "hypertension" in text and not any(BP_DRUG.search(n) for n in names):  # stage 1 without a drug
            h.blood_pressure(review, h.gauss(144, 5, 136, 154, 0), h.gauss(83, 3, 76, 90, 0))
        else:
            h.blood_pressure(review, h.gauss(136, 6, 124, 148, 0), h.gauss(77, 4, 68, 86, 0))
    # The blood tests follow the conditions and medicines on the day of the bloods.
    text = (" ".join(c for c, d in plan["conditions"] if d < bloods).lower() + " "
            + " ".join(i["medication"].lower() for i in plan["medicines"] if _day(i["date"]) < bloods))
    if re.search(r"hypertension|heart failure|diabetes|kidney|ramipril|metformin", text):
        _renal_panel(h, bloods, year, plan, 4.2)
    if re.search(r"statin|diabetes", text):
        lipids = plan["lipids"]
        ldl = round(lipids[0] + h.rng.uniform(-0.2, 0.2), 1)
        hdl = round(lipids[1] + h.rng.uniform(-0.1, 0.1), 1)
        triglycerides = h.gauss(1.4, 0.3, 0.8, 2.0)
        h.gauss(24, 5, 12, 38, 0)  # a former yearly ALT: kept so the random stream stays the same (NG238 1.11.2)
        # The lipid profile 3 months after a statin start (_statin_retest) is the lipid test of a review that comes
        # before it or up to a month after it. The values are still drawn, so the random stream stays the same.
        statin = _statin_start(h.case)
        if not (statin and statin <= bloods <= statin + timedelta(days=STATIN_RETEST_DAYS + 30)):
            h.result(bloods, "Total cholesterol", round(ldl + hdl + triglycerides / 2.2, 1), "mmol/L")  # Friedewald
            h.result(bloods, "LDL cholesterol", ldl, "mmol/L")
            h.result(bloods, "HDL cholesterol", hdl, "mmol/L")
            h.result(bloods, "Triglycerides", triglycerides, "mmol/L")
    if "levothyroxine" in text:
        h.result(bloods, "Thyroid stimulating hormone", h.gauss(1.9, 0.6, 0.6, 3.6), "mU/L")
    if "diabetes" in text:
        h.result(bloods, "Haemoglobin A1c (IFCC)", h.gauss(53, 3, 47, 60, 0), "mmol/mol")
        h.result(h.weekday(bloods + timedelta(days=182)), "Haemoglobin A1c (IFCC)", h.gauss(53, 3, 47, 60, 0), "mmol/mol")
        h.procedure(h.weekday(review - timedelta(days=60)), "Diabetic eye screening")
        h.procedure(review, "Diabetic foot examination")


def _renal_panel(h: History, day: date, year: int, plan: dict, potassium: float, until: date | None = None) -> None:
    """Write sodium, potassium, creatinine and eGFR. The eGFR follows the yearly trajectory of the plan."""
    day = open_day(day)
    egfr = plan["egfr_last"] + plan["egfr_slope"] * (plan["last_year"] - year)
    egfr = round(egfr if year == plan["last_year"] else egfr + h.rng.uniform(-1, 1))
    age = day.year - int(h.case["patient"]["birth_year"])
    equation = egfr_equation(day)[0]
    h.result(day, "Serum sodium", h.gauss(139, 1.5, 135, 143, 0), "mmol/L", "glomerular", until=until)
    h.result(day, "Serum potassium", h.gauss(potassium, 0.2, 3.8, 5.0), "mmol/L", "glomerular", until=until)
    h.result(day, "Serum creatinine", creatinine_for_egfr(egfr, day, age, not plan["male"]), "umol/L", "glomerular",
             until=until)
    h.result(day, f"Estimated glomerular filtration rate ({equation})", egfr, "mL/min/{1.73_m2}", "glomerular",
             until=until)


def _lipid_profile(h: History, day: date, total: float, male: bool, ldl: float | None = None) -> None:
    """Write HDL, triglycerides and LDL for a total cholesterol that is already written. LDL comes from the
    Friedewald equation. A given LDL sets the triglycerides, inside 0.8 to 3.0 mmol/L."""
    hdl = h.gauss(1.25 if male else 1.5, 0.15, 1.0, 1.9)
    if ldl is None:
        triglycerides = h.gauss(1.4, 0.3, 0.8, 2.2)
    else:
        triglycerides = round(min(3.0, max(0.8, (total - ldl - hdl) * 2.2)), 1)
    h.result(day, "LDL cholesterol", round(total - hdl - triglycerides / 2.2, 1), "mmol/L")
    h.result(day, "HDL cholesterol", hdl, "mmol/L")
    h.result(day, "Triglycerides", triglycerides, "mmol/L")


def _hypertension_workup(h: History, plan: dict, onset: date) -> None:
    """Write the tests at the diagnosis of hypertension and the lifestyle advice.

    NICE NG136 1.3.3 [2011, amended 2019]: urine albumin:creatinine ratio and a dipstick for haematuria;
    plasma glucose (HbA1c from 2019), electrolytes, creatinine, eGFR, total and HDL cholesterol; the fundi;
    a 12-lead ECG. NG136 1.4.1 [2004]: lifestyle advice. The diagnosis uses ABPM from CG127 and repeated clinic
    readings before it. All diagnoses in the cases come before 2019, so the record has plasma glucose.
    """
    stage_1, day = _stage_1(h.case, onset), onset - timedelta(days=7)
    if onset >= CG127_PUBLISHED:  # daytime ABPM: stage 1 is 135/85 to 149/94, stage 2 from 150/95
        clinic_day = open_day(onset - timedelta(days=21))  # the clinic reading of _first_presentation
        clinic = next(r["valueString"] for d, r in h.resources
                      if d == clinic_day and r.get("code", {}).get("text") == "Blood pressure")
        clinic_systolic, clinic_diastolic = (int(v) for v in clinic.split()[0].split("/"))
        (sys_low, sys_high), (dia_low, dia_high) = ((136, 148), (80, 89)) if stage_1 else ((150, 170), (86, 100))
        systolic = min(max(clinic_systolic - h.gauss(8, 3, 2, 14, 0), sys_low), sys_high)  # lower than in clinic
        diastolic = min(max(clinic_diastolic - h.gauss(4, 2, 1, 8, 0), dia_low), dia_high)
        h.finding(onset - timedelta(days=13), "Ambulatory blood pressure, daytime average",
                  f"{systolic}/{diastolic} mmHg")
    else:
        for days in (14, 7):
            h.blood_pressure(onset - timedelta(days=days),
                             h.gauss(150, 4, 142, 158, 0) if stage_1 else h.gauss(164, 4, 160, 174, 0),
                             h.gauss(88, 3, 82, 96, 0) if stage_1 else h.gauss(95, 4, 88, 104, 0))
    _renal_panel(h, day, onset.year, plan, 4.2)
    h.result(day, "Plasma glucose", h.gauss(5.6, 0.4, 4.8, 6.6), "mmol/L")
    if not any("cholesterol" in c.lower() and abs((d - onset).days) <= 31 for c, d in plan["conditions"]):
        statin = _statin_start(h.case)
        on_statin = statin is not None and statin < onset
        h.result(day, "Total cholesterol", h.gauss(4.4, 0.3, 3.8, 5.0) if on_statin else h.gauss(5.6, 0.3, 5.0, 6.2),
                 "mmol/L")
        h.result(day, "HDL cholesterol", h.gauss(1.25 if plan["male"] else 1.5, 0.15, 1.0, 1.9), "mmol/L")
    h.result(day, "Urine albumin:creatinine ratio", h.gauss(1.2, 0.5, 0.3, 2.5), "mg/mmol")
    h.finding(day, "Urine dipstick for blood", "Negative", "laboratory")
    h.finding(day, "12-lead ECG", "Sinus rhythm. No left ventricular hypertrophy.", "procedure")
    h.finding(onset, "Fundoscopy", "No hypertensive retinopathy.")
    h.procedure(onset, "Lifestyle advice for hypertension")


def _antihypertensive_follow_up(h: History, plan: dict, order: dict) -> None:
    """Write the blood pressures around one antihypertensive start or dose change.

    A first start for hypertension long after the diagnosis follows 2 raised readings in the 3 months before
    it: persistent stage 1 under 80 (NICE NG136 1.4.10), or a clinic reading over 150/90 over 80 (1.4.13).
    Then a blood pressure about 4 weeks after the start (see BP_DRUG).
    """
    start = _day(str(order["date"]))
    diagnosis = min((d for c, d in plan["conditions"] if "hypertension" in c.lower()), default=None)
    orders = _bp_orders(h.case)
    first = all(_day(str(o["date"])) >= start for o in orders)
    if _for_hypertension(order) and first and diagnosis and start > diagnosis + timedelta(days=30):
        for lead in (h.rng.randint(42, 70), h.rng.randint(10, 21)):
            h.blood_pressure(start - timedelta(days=lead), h.gauss(158, 4, 152, 166, 0), h.gauss(91, 3, 86, 98, 0))
    h.blood_pressure(start + timedelta(days=h.rng.randint(21, 35)), h.gauss(138, 4, 130, 146, 0),
                     h.gauss(80, 3, 72, 88, 0))


def _palpitations_workup(h: History, plan: dict, start: date) -> None:
    """Write the tests before a beta-blocker for palpitations: a 12-lead ECG with renal function and TSH,
    then an ambulatory ECG with short runs of supraventricular tachycardia (SVT) during the palpitations. The
    metoprolol SmPC lists SVT as an indication. The tests are our choice."""
    day = start - timedelta(days=h.rng.randint(28, 42))
    h.finding(day, "12-lead ECG", "Sinus rhythm. No arrhythmia.", "procedure")
    _renal_panel(h, day, start.year, plan, 4.2)
    h.result(day, "Thyroid stimulating hormone", h.gauss(2.0, 0.6, 0.8, 3.5), "mU/L")
    h.finding(start - timedelta(days=h.rng.randint(10, 18)), "24-hour ambulatory ECG",
              "Sinus rhythm with short runs of supraventricular tachycardia during the reported palpitations. No atrial fibrillation.", "procedure")


def _statin_monitoring(h: History, plan: dict) -> None:
    """Write the lipid and ALT tests around the statin start that the earlier history does not hold.

    NICE NG238 (2023): before the start, a full lipid profile and a transaminase (1.5.5); at 2 to 3 months,
    both again (1.11.1); at 12 months, a transaminase, "but not again unless clinically indicated" (1.11.2).
    The three consultations say that CG67 (2008) and CG181 (2014) had the same transaminase schedule; we
    did not read those two guidelines. A statin that starts more than 6 months after the diagnosis follows
    a deferral at the diagnosis, a lipid profile every second review, and a new profile and ALT before it.
    """
    male, statin = plan["male"], _statin_start(h.case)
    for day, total, ldl in h.lipids_to_complete:
        _lipid_profile(h, day, total, male, ldl)
    if statin is None:
        return
    diagnosis = min((d for c, d in plan["conditions"] if "cholesterol" in c.lower()), default=None)
    if diagnosis and statin - diagnosis > timedelta(days=180):
        h.procedure(diagnosis, "Cardiovascular risk assessment")
        h.procedure(diagnosis, "Lifestyle advice for hypercholesterolaemia")
        h.finding(diagnosis, "Statin therapy", "Declined; prefers to try lifestyle change first", "social-history")
        untreated = [b for b in plan["bloods"] if diagnosis + timedelta(days=90) < b < statin - timedelta(days=90)]
        for bloods in untreated[::2]:
            total = h.gauss(6.8, 0.3, 6.2, 7.4)
            h.result(bloods, "Total cholesterol", total, "mmol/L")
            _lipid_profile(h, bloods, total, male)
    if diagnosis is None or statin - diagnosis > timedelta(days=180):
        day = statin - timedelta(days=h.rng.randint(7, 14))
        total = h.gauss(6.7, 0.3, 6.2, 7.4) if diagnosis else h.gauss(5.4, 0.3, 4.8, 6.0)
        h.result(day, "Total cholesterol", total, "mmol/L")
        _lipid_profile(h, day, total, male)
        h.result(day, "Alanine aminotransferase", h.gauss(22, 5, 12, 34, 0), "U/L")
        if diagnosis:  # risk scoring is for primary prevention, not for a statin after angina
            h.procedure(statin, "Cardiovascular risk assessment")
    year_on = statin + timedelta(days=365)  # with the review bloods nearest to it, when they are close
    near = sorted((b for b in plan["bloods"] if abs((b - year_on).days) <= 60), key=lambda b: abs((b - year_on).days))
    h.result(near[0] if near else year_on, "Alanine aminotransferase", h.gauss(24, 5, 12, 38, 0), "U/L")


def _treatment_monitoring(h: History, plan: dict | None) -> None:
    """Write the diagnosis work-up of hypertension and the monitoring around the antihypertensive and statin
    starts. It comes after all other history, so the random values of the earlier history stay the same."""
    if plan is None:
        return
    for condition, onset in plan["conditions"]:
        if "hypertension" in condition.lower():
            _hypertension_workup(h, plan, onset)
    for order in _bp_orders(h.case):
        if "palpitation" in (order.get("note") or "").lower():
            _palpitations_workup(h, plan, _day(str(order["date"])))
        _antihypertensive_follow_up(h, plan, order)
    _statin_monitoring(h, plan)
    for change in _levothyroxine_steps(h.case)[1:]:  # BTA 2015: TSH 6 to 8 weeks after a dose change
        h.result(change + timedelta(days=56), "Thyroid stimulating hormone", h.gauss(2.2, 0.5, 1.2, 3.5), "mU/L")


def _seated_bp(h: History, day: date) -> tuple[int, int]:
    """Return a seated blood pressure that fits the hypertension and its treatment on the day, as in _review."""
    hypertension = any("hypertension" in c.lower() and onset <= day for c, onset in _conditions(h.case))
    treated = any(_day(str(order["date"])) <= day for order in _bp_orders(h.case))
    if hypertension and not treated:
        return h.gauss(144, 5, 136, 154, 0), h.gauss(83, 3, 76, 90, 0)
    if hypertension:
        return h.gauss(136, 6, 124, 148, 0), h.gauss(77, 4, 68, 86, 0)
    return h.gauss(128, 7, 116, 138, 0), h.gauss(74, 5, 64, 84, 0)


def _background(case: dict) -> list[dict]:
    """Return the resources of the Synthea background of the case, or an empty list."""
    path = BACKGROUND / f"{case['id']}.json"
    return json.loads(path.read_text())["resources"] if path.exists() else []


def _height(case: dict) -> float | None:
    """Return the latest height in metres from the Synthea background, or None."""
    heights = [r for r in _background(case) if r.get("code", {}).get("text") == "Height"]
    return heights[-1]["valueQuantity"]["value"] / 100 if heights else None


def _latest_count(case: dict, day: date) -> tuple[date | None, dict[str, float]]:
    """Return the day and the values of the latest Synthea blood count on or before the day."""
    counts: dict[date, dict[str, float]] = {}
    for r in _background(case):
        if r["resourceType"] == "Observation" and "valueQuantity" in r and _day(r["effectiveDateTime"]) <= day:
            counts.setdefault(_day(r["effectiveDateTime"]), {})[r["code"]["text"]] = r["valueQuantity"]["value"]
    counts = {d: c for d, c in counts.items() if "Haemoglobin" in c}
    return (max(counts), counts[max(counts)]) if counts else (None, {})


def _pulse_label(case: dict) -> str:
    """Return the pulse label of the authored record, or "Heart rate"."""
    return next((i["code"] for i in case["record"] if i["type"] == "Observation"
                 and re.search(r"pulse|heart rate", i["code"], re.I)), "Heart rate")


def _pulse(h: History, day: date) -> int:
    """Return a resting pulse for the day: lower on a rate-limiting medicine."""
    slowing = any(RATE_LIMITING.search(m["medication"]) and _day(str(m["date"])) <= day for m in _medicines(h.case))
    return h.gauss(64, 3, 60, 70, 0) if slowing else h.gauss(74, 6, 62, 88, 0)


def _authored(case: dict, pattern: str, until: date) -> bool:
    """Return True when the authored record holds an observation that matches the pattern on or before the day."""
    return any(i["type"] == "Observation" and re.search(pattern, i["code"], re.I) and _day(str(i["date"])) <= until
               for i in case["record"])


def _dementia_workup(h: History, plan: dict | None) -> dict:
    """Write the GP memory consultation and its blood tests, the memory clinic baseline at the diagnosis, and the
    blood pressure and weight before the statin start. It comes after all other history, so the random values of
    the earlier history stay the same. Return the BMI, the height and whether the case has an authored weight."""
    case = h.case
    diagnosis = _day(str(case["baseline"]["diagnosis_date"]))
    labs: dict[date, set[str]] = {}
    for day, resource in h.resources:
        if resource["resourceType"] == "Observation" and resource["category"][0]["text"] == "laboratory":
            labs.setdefault(day, set()).add(resource["code"]["text"])
    window = [d for d in sorted(labs) if diagnosis - timedelta(days=SCREEN_WINDOW_DAYS) <= d <= diagnosis]
    # The GP takes the bloods before the referral, so before the brain scan of the memory clinic.
    scan = min((_day(str(s["date"])) for s in case.get("imaging", []) if _day(str(s["date"])) <= diagnosis),
               default=diagnosis)
    near = [d for d in window if d <= scan - timedelta(days=7)]
    bloods = near[-1] if near else open_day(scan - timedelta(days=h.rng.randint(35, 70)))
    done = set().union(*(labs[d] for d in window if d <= bloods))  # no earlier test of the window is repeated
    h.encounter(bloods - timedelta(days=h.rng.randint(5, 10)), "GP consultation", ["Memory problems"], until=diagnosis)

    def lab(text: str, value: float, unit: str) -> None:
        if text not in done:
            h.result(bloods, text, value, unit, until=diagnosis)

    if "Serum sodium" not in done and plan is not None:
        _renal_panel(h, bloods, bloods.year, plan, 4.2, until=diagnosis)
    lab("Alanine aminotransferase", h.gauss(22, 5, 12, 34, 0), "U/L")
    lab("Serum alkaline phosphatase", h.gauss(80, 15, 45, 120, 0), "U/L")
    lab("Serum bilirubin", h.gauss(9, 3, 4, 18, 0), "umol/L")
    lab("Serum albumin", h.gauss(41, 2, 37, 46, 0), "g/L")
    lab("Thyroid stimulating hormone", h.gauss(1.9, 0.6, 0.6, 3.6), "mU/L")
    diabetes = any("diabetes" in c.lower() and onset <= bloods for c, onset in _conditions(case))
    lab("Haemoglobin A1c (IFCC)", h.gauss(53, 3, 47, 60, 0) if diabetes else h.gauss(38, 2, 33, 41, 0), "mmol/mol")
    lab("Serum vitamin B12", h.gauss(330, 80, 190, 520, 0), "pmol/L")
    lab("Serum folate", h.gauss(8.5, 2.5, 4.5, 15.0), "ug/L")

    if not _authored(case, r"pulse|heart rate", diagnosis):
        h.result(diagnosis, _pulse_label(case), _pulse(h, diagnosis), "/min", category="vital-signs", until=diagnosis)
    h.blood_pressure(diagnosis, *_seated_bp(h, diagnosis), until=diagnosis)
    height = _height(case)
    weighed = case["id"] in NO_WEIGHT or re.search(r"\d kg", json.dumps(case["record"])) is not None
    bmi = h.gauss(25.0, 2.0, 21.5, 29.0)
    if height and not weighed:  # an authored weight carries the weight story of its case
        h.result(diagnosis, "Body weight", round(bmi * height ** 2, 1), "kg", category="vital-signs", until=diagnosis)

    statin = _statin_start(case)
    if statin and h.start <= statin <= h.end:
        pressures = [d for d, r in h.resources if r.get("code", {}).get("text") == "Blood pressure"]
        if not any(statin - timedelta(days=90) <= d <= statin for d in pressures):
            h.blood_pressure(statin, *_seated_bp(h, statin))
        if height and not weighed:
            h.result(statin, "Body weight", round(h.gauss(bmi, 0.6, bmi - 1.5, bmi + 1.5) * height ** 2, 1), "kg",
                     category="vital-signs")

    # The FBC, calcium and CRP of the screen come last, so the values above stay the same.
    counted, _ = _latest_count(case, bloods)
    if counted is None or counted < diagnosis - timedelta(days=SCREEN_WINDOW_DAYS):
        _blood_count(h, bloods, diagnosis)
    calcium, crp = h.gauss(2.35, 0.05, 2.25, 2.48, 2), h.gauss(2.0, 1.0, 0.5, 4.5)
    lab("Adjusted calcium", calcium, "mmol/L")
    lab("C-reactive protein", crp, "mg/L")
    return {"bmi": bmi, "height": height, "weighed": weighed}


def _blood_count(h: History, day: date, until: date) -> None:
    """Write a full blood count near the latest one of the Synthea background, with the indices that an analyser
    derives from the haemoglobin, the MCV and the MCHC (see synthea_background.consistent_red_cell_indices)."""
    sex = h.case["patient"]["gender"]
    _, last = _latest_count(h.case, day)
    haemoglobin = h.gauss(last.get("Haemoglobin", 145 if sex == "male" else 134), 4, *UK_HAEMOGLOBIN[sex], 0)
    mcv = h.gauss(last.get("Mean cell volume", 89.0), 1.0, *MCV_RANGE)
    hct_low, hct_high = UK_HAEMATOCRIT[sex]
    low = math.ceil(max(UK_MCHC[0], UK_MCH[0] * 1000 / mcv, haemoglobin / hct_high))
    high = math.floor(min(UK_MCHC[1], UK_MCH[1] * 1000 / mcv, haemoglobin / hct_low))
    if low > high:
        raise ValueError(f"{h.case['id']}: no MCHC keeps the blood count of {day} in the UK ranges")
    mchc = h.gauss(last.get("Mean cell haemoglobin concentration", 330), 4, low, high, 0)
    white = h.gauss(last.get("White blood cell count", 6.5), 0.8, *UK_COUNTS[WHITE_CELLS][1])
    platelets = h.gauss(last.get("Platelet count", 250), 25, *UK_COUNTS[PLATELETS][1], 0)
    haematocrit = haemoglobin / mchc
    for text, value, unit, ucum in (
        ("White blood cell count", white, "10^9/L", "10*9/L"),
        ("Red blood cell count", round(haematocrit / mcv * 1000, 2), "10^12/L", "10*12/L"),
        ("Haemoglobin", haemoglobin, "g/L", "g/L"),
        ("Haematocrit", round(haematocrit, 2), "L/L", "L/L"),
        ("Mean cell volume", mcv, "fL", "fL"),
        ("Mean cell haemoglobin", round(mcv * mchc / 1000, 1), "pg", "pg"),
        ("Mean cell haemoglobin concentration", mchc, "g/L", "g/L"),
        ("Platelet count", platelets, "10^9/L", "10*9/L"),
    ):
        h.result(day, text, value, unit, until=until, ucum=ucum)


def _last_visit(h: History) -> date:
    """Return the last authored visit before the story, or the baseline assessment (as in _later_reviews)."""
    visits = [_day(str(i["date"])) for i in h.case["record"] if i["type"] == "Encounter"]
    return max([d for d in visits if d <= h.issue_end] + [_day(str(h.case["baseline"]["date"]))])


def _pulse_free(h: History, day: date) -> bool:
    """Return True when no authored pulse is within 28 days of the day and no written pulse within 14 days."""
    authored = [_day(str(i["date"])) for i in h.case["record"]
                if i["type"] == "Observation" and re.search(r"pulse|heart rate", i["code"], re.I)]
    written = [d for d, r in h.resources if re.search(r"pulse|heart rate", r.get("code", {}).get("text", ""), re.I)]
    return all(abs((day - d).days) > 28 for d in authored) and all(abs((day - d).days) > 14 for d in written)


def _antipsychotic_start(h: History) -> None:
    """Write the baseline ECG, pulse and blood pressure on the day an antipsychotic starts (see ANTIPSYCHOTIC)."""
    for order in _medicines(h.case):
        day = _day(str(order["date"]))
        authored = any(i["type"] == "Observation" and "ECG" in i["code"] and _day(str(i["date"])) == day
                       for i in h.case["record"])
        if ANTIPSYCHOTIC.search(order["medication"]) and not authored:
            pulse = _pulse(h, day)
            h.result(day, _pulse_label(h.case), pulse, "/min", category="vital-signs")
            h.blood_pressure(day, *_seated_bp(h, day))
            h.finding(day, "12-lead ECG", f"Sinus rhythm, rate {pulse} per minute. QTc {h.gauss(418, 10, 400, 440, 0)} ms.",
                      "procedure")


def _cholinesterase_pulses(h: History) -> None:
    """Write the pulse checks after each cholinesterase inhibitor start and dose change (see CHOLINESTERASE): a month
    after a start that a dose change follows after more than 6 weeks, on the day of each dose change, a month after
    the last change, and then every STABLE_PULSE_DAYS. Without a dose change, the first check after the start comes at
    STABLE_PULSE_DAYS: the authored order holds the plan of the first review. The checks end at the last authored
    visit before the story. None comes within 28 days of an authored pulse or 14 days of a written one."""
    orders = [m for m in _medicines(h.case) if CHOLINESTERASE.search(m["medication"])]
    steps = sorted({_day(str(m["date"])) for m in orders}
                   | {_day(found) for m in orders for found in STARTED_ON.findall(m.get("note") or "")})
    if not steps:
        return
    end, days = _last_visit(h), []
    for step, following in zip(steps, steps[1:]):
        if following - step > timedelta(days=42):
            days.append(h.weekday(step + timedelta(days=28), jitter=3))
        days.append(open_day(following))
    day = h.weekday(steps[-1] + timedelta(days=28 if len(steps) > 1 else STABLE_PULSE_DAYS), jitter=3)
    while day <= end:
        days.append(day)
        day = h.weekday(day + timedelta(days=STABLE_PULSE_DAYS), jitter=7)
    for day in days:
        value = _pulse(h, day)
        if day <= end and _pulse_free(h, day):
            h.result(day, _pulse_label(h.case), value, "/min", category="vital-signs")


def _diabetes_review_extras(h: History, plan: dict | None, measures: dict) -> None:
    """Write the urine albumin:creatinine ratio with the bloods of each diabetes review, and a weight at the review
    when the case has no authored weight (see NICE QS209 above). No weight comes within 28 days of another."""
    if plan is None:
        return
    reviews = sorted(d for d, r in h.resources if r["resourceType"] == "Encounter"
                     and any("diabetes" in c["text"].lower() for c in r.get("reasonCode", []))
                     and r["type"][0]["text"] == "Long-term conditions annual review")
    height, bmi = measures["height"], measures["bmi"]
    for review in reviews:
        bloods = max((b for b in plan["bloods"] if b <= review), default=review)
        h.result(bloods, "Urine albumin:creatinine ratio", h.gauss(1.4, 0.6, 0.4, 2.9), "mg/mmol")
        weight = round(h.gauss(bmi, 0.6, bmi - 1.5, bmi + 1.5) * (height or 0) ** 2, 1)
        weights = [d for d, r in h.resources if r.get("code", {}).get("text") == "Body weight"]
        if height and not measures["weighed"] and all(abs((review - d).days) > 28 for d in weights):
            h.result(review, "Body weight", weight, "kg", category="vital-signs")


def chronic_history(case: dict) -> list[dict]:
    """Return the long-term care history of the case, oldest first, as FHIR resources."""
    h = History(case)
    male = case["patient"]["gender"] == "male"
    conditions, medicines = _conditions(case), _medicines(case)
    for condition, onset in conditions:
        _first_presentation(h, condition, onset, male)
    plan = _annual_reviews(h, conditions, [m for m in medicines if not NO_ISSUE_HISTORY.search(m["medication"])], male)
    _issue_history(h, [m for m in medicines if not NO_ISSUE_HISTORY.search(m["medication"])])
    _later_reviews(h, plan)
    _first_year_review(h, plan)
    statin = _statin_start(case)
    if statin and not any("cholesterol" in c.lower() for c, _ in conditions):  # for example after angina
        _statin_retest(h, statin, h.gauss(4.3, 0.3, 3.6, 5.0), h.gauss(25, 5, 12, 36, 0))
    _treatment_monitoring(h, plan)
    _issue_history(h, [m for m in medicines if CONTINUOUS_SCENARIO_MEDICINE.search(m["medication"])])
    count = len(h.resources)
    measures = _dementia_workup(h, plan)
    _antipsychotic_start(h)
    _cholinesterase_pulses(h)
    _diabetes_review_extras(h, plan, measures)
    _issue_history(h, [m for m in medicines if CONTROLLED.search(m["medication"])
                       and "when needed" not in m["dosage"].lower()], CONTROLLED_DAYS)
    # The work-up and the later monitoring have their own ID series, so the IDs of the earlier history, which units
    # cite, stay the same.
    workup, history = h.resources[count:], h.resources[:count]
    prefix = case["patient"]["id"].lower().replace("-", "")
    out = []
    for series, pairs in (("h", history), ("d", workup)):
        for index, (day, resource) in enumerate(sorted(pairs, key=lambda pair: pair[0]), start=1):
            out.append((day, {
                **resource, "id": f"{prefix}-bg-{series}{index:04d}", "meta": {"tag": [SYNTHETIC_TAG]},
                "subject": {"reference": f"Patient/{case['patient']['id']}"},
            }))
    return [resource for _, resource in sorted(out, key=lambda pair: pair[0])]
