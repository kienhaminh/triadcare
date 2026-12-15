## Required output format

Return a single JSON object and no text outside the JSON object. Use these four keys:

```json
{
  "findings": [
    {
      "claim": "Exact clinical fact in English.",
      "relevance": "core | background",
      "qualifiers": "Severity, dose, frequency, measurement value, or limitation.",
      "verbatim_quote": "Short exact phrase (<= 15 words) for key quotes, dates, or explicit requests, or null.",
      "event_date": "Event date or time period, or null if unknown.",
      "report_date": "Document or check-in date, or null.",
      "reporter": "patient, caregiver, clinician, or record label.",
      "source_perspective": "direct_patient | direct_caregiver | relayed_by_caregiver | third_party_via_reporter | clinician_record | imaging_model",
      "uncertainty": "Doubts, hedging, or estimate bounds stated in the source, or null.",
      "source_ids": ["exact_full_source_id"]
    }
  ],
  "not_established": [
    {
      "item": "Requested or relevant point that is not established.",
      "reason": "Why the evidence does not establish it, including empty searches or limits.",
      "checked_sources": ["query:query_fhir/Type or source ID checked"]
    }
  ],
  "conflicts": [
    {
      "topic": "Subject where two sources or time points disagree.",
      "side_a": "First statement with date or reporter.",
      "sources_a": ["exact_full_source_id"],
      "side_b": "Conflicting statement with date or reporter.",
      "sources_b": ["exact_full_source_id"]
    }
  ],
  "not_read": [
    {
      "scope": "Dates, reporters, resource types, or studies not inspected.",
      "reason": "Why it was not inspected."
    }
  ]
}
```

Rules for the JSON output:
- Write all text fields in English.
- Put every claim in `findings` with at least one exact full ID in `source_ids`.
- Set `"relevance"` to `"core"` for findings that directly answer or materially inform the physician's request.
- Include all acute changes, urgent/emergency visits, new medications, care barriers, and delays within the current episode as `"core"`.
- Use `"background"` only for older pre-episode history (such as prior completed repeat orders or unrelated baseline labs).
- Put each distinct clinical event, care barrier, or delay reason in its own finding entry rather than inside another finding's qualifiers.
- Preserve exact medication doses, protective actions, refusals, subject ownership, dates, values, and doubts.
- Preserve key distress remarks and any later clarifications or withdrawals in `claim` and as short verbatim quotes (`<= 15` words).
- Set `"source_perspective"` to `relayed_by_caregiver` when a caregiver relays patient remarks, and `third_party_via_reporter` for third-party accounts.
- Use `query:` IDs only for `query:query_fhir/<ResourceType>` or `query:list_imaging_studies`.
- Never shorten a `message_id` to `:seq-K` and never cite an agent name as a source.
- Record gaps in `not_established`, disagreements in `conflicts`, and uninspected areas in `not_read` (use `[]` when empty).
