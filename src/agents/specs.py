"""Declarative agent specifications loading system prompts via PromptLoader."""

from __future__ import annotations

from dataclasses import dataclass

from src.prompts import PromptLoader

_DEFAULT_LOADER = PromptLoader()


@dataclass(frozen=True)
class AgentSpec:
    """Metadata, prompt text, tool list, and delegation summary for one agent."""

    key: str
    name: str
    prompt: str
    tools: tuple[str, ...] = ()
    consult: str = ""
    prompt_name: str = ""

    def load_prompt(self, loader: PromptLoader | None = None) -> str:
        """Return the prompt text from loader, or return the default prompt."""
        if loader is None:
            return self.prompt
        return loader.load(self.prompt_name or self.key)


EHR_SPEC = AgentSpec(
    key="ehr",
    name="EHR Agent",
    prompt=_DEFAULT_LOADER.load("ehr"),
    prompt_name="ehr",
    tools=(
        "read_physician_messages",
        "list_fhir_records",
        "query_fhir",
    ),
    consult=(
        "EHR queries the configured FHIR server. It can count or list accessible patients "
        "without a patient ID, resolve a patient from a name or partial identifier, and "
        "query clinical records. Put the patient ID in scope, or the name in the "
        "question. Name the resource types and dates in scope when known. The supplied chat is "
        "context, not evidence. The specialist cites fhir: source IDs inline and names what EHR "
        "did not read. "
    ),
)

RADIOLOGIST_SPEC = AgentSpec(
    key="radiologist",
    name="Radiologist Agent",
    prompt=_DEFAULT_LOADER.load("radiologist"),
    prompt_name="radiologist",
    tools=(
        "read_physician_messages",
        "list_imaging_studies",
        "read_imaging_results",
        "analyze_imaging_study",
    ),
    consult=(
        "Radiologist can list catalogued MRI/PET/DTI studies and run the configured analysis "
        "services. It receives processed measurements, not image pixels or a visual scan "
        "review. Put the patient ID and any requested study ID in scope. Name the "
        "measurement the question needs in return. The specialist cites the "
        "study and result IDs inline and names what Radiologist did not read. "
    ),
)

CARE_SPEC = AgentSpec(
    key="care",
    name="Care Agent",
    prompt=_DEFAULT_LOADER.load("care"),
    prompt_name="care",
    tools=(
        "read_physician_messages",
        "read_check_ins",
    ),
    consult=(
        "Care reviews stored patient and caregiver check-ins. They are separate from the "
        "FHIR record and from the supplied chat. Put patient_id, the period, as_of, "
        "and the reporters in scope. Name the topics. The specialist cites message IDs "
        "inline and names the dates, reporters, or topics Care did not read. "
    ),
)

CARE_DIRECT_SPEC = AgentSpec(
    key="care_direct",
    name="Care Agent",
    prompt=_DEFAULT_LOADER.load("care_direct"),
    prompt_name="care_direct",
    tools=("read_check_ins",),
)

DOCTOR_SPEC = AgentSpec(
    key="doctor",
    name="Doctor Agent",
    prompt=_DEFAULT_LOADER.load("doctor"),
    prompt_name="doctor",
    tools=(
        "consult_ehr",
        "consult_radiologist",
        "consult_care",
        "propose_record_update",
        "revise_record_proposal",
        "list_record_proposals",
    ),
)

SINGLE_AGENT_SPEC = AgentSpec(
    key="single_agent",
    name="Doctor Agent",
    prompt=_DEFAULT_LOADER.load("single_agent"),
    prompt_name="single_agent",
    tools=(
        "list_fhir_records",
        "query_fhir",
        "list_imaging_studies",
        "read_imaging_results",
        "analyze_imaging_study",
        "read_check_ins",
        "propose_record_update",
        "revise_record_proposal",
        "list_record_proposals",
    ),
)

AGENT_SPECS: dict[str, AgentSpec] = {
    "ehr": EHR_SPEC,
    "radiologist": RADIOLOGIST_SPEC,
    "care": CARE_SPEC,
    "care_direct": CARE_DIRECT_SPEC,
    "doctor": DOCTOR_SPEC,
    "single_agent": SINGLE_AGENT_SPEC,
}

SPECIALIST_SPECS: dict[str, AgentSpec] = {
    "ehr": EHR_SPEC,
    "radiologist": RADIOLOGIST_SPEC,
    "care": CARE_SPEC,
}


def get_agent_spec(key: str) -> AgentSpec:
    """Return the AgentSpec for key, or raise ValueError when unknown."""
    spec = AGENT_SPECS.get(key)
    if spec is None:
        raise ValueError(f"Unknown agent spec: {key!r}")
    return spec
