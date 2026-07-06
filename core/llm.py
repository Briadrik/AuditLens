"""
core/llm.py
-----------
LLM HTTP client, prompt templates, and response parser.
Zero GUI imports — fully unit-testable.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from .ocr import PageResult


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class LLMConfig:
    url: str = "http://localhost:1234/v1/chat/completions"
    model: str = "openai/gpt-oss-20b"
    timeout: int = 600
    max_tokens: int = 2500
    max_context_chars: int = 12_000
    retries: int = 3


# ---------------------------------------------------------------------------
# Prompt temperature per mode
# ---------------------------------------------------------------------------

PROMPT_TEMPERATURES: dict[str, float] = {
    "vendor_audit":  0.1,
    "summary":       0.2,
    "checklist":     0.3,
    "approvals":     0.2,
    "extract":       0.0,
    "questions":     0.7,
    "project_vendor_governance_audit": 0.1,
}

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_DOCUMENT_WRAPPER = (
    "Below is content extracted from a scanned document.\n"
    "----- BEGIN DOCUMENT -----\n"
    "{text}\n"
    "----- END DOCUMENT -----\n"
)

_PROMPTS: dict[str, str] = {

    "vendor_audit": (
        "You are a PhD-level audit analyst specialising in vendor risk, procurement controls, "
        "and data-privacy compliance.\n\n"
        "### Hard rules\n"
        "- Never fabricate data. If a fact is absent, write \"Not found\".\n"
        "- If the policy only implies a control, write \"Inferred\" and give a brief justification.\n"
        "- For every extracted field return:\n"
        "  1. value — the extracted or inferred value\n"
        "  2. snippet — up to 300 characters of surrounding text\n"
        "  3. confidence — High / Medium / Low\n"
        "  4. status — Found / Inferred / Not found\n\n"
        "### Fields to extract (return as a single JSON object)\n"
        "Vendor Name, Contact Details, Business Function, Department Using App, "
        "Deployment Model (SaaS/On-Prem/Hybrid), Data Types Accessed, Data Storage Location, "
        "Encryption Standards, Authentication Method, Access Control & Permissions, "
        "Security Certifications, Vulnerability Management, Incident Response & Breach History, "
        "Compliance Regulations, Data Processing Agreement (DPA), SLA & Uptime Guarantees, "
        "Subprocessor List & Data Sharing, Right to Audit Clause, Integration with Core Systems, "
        "API Usage & Scopes, Third-party Dependencies, Licensing Model & Cost, "
        "Contract Duration & Renewal, Support & Escalation Paths, Vendor Stability & Reputation, "
        "Contractual Documents Available, Overall Risk Level (Low/Medium/High), Recommended Actions\n\n"
        "### Semantic hints\n"
        "- Contact Details: 'contact', 'DPO', 'data protection officer', 'support', 'helpdesk', 'email'\n"
        "- Deployment Model: 'SaaS', 'cloud', 'on-prem', 'hosted', 'hybrid'\n"
        "- Encryption: 'AES', 'TLS', 'at rest', 'in transit', 'RSA'\n"
        "- Auth: 'SSO', 'OAuth', 'SAML', 'MFA', '2FA', 'API key'\n"
        "- Access Control: 'RBAC', 'role', 'least privilege', 'permissions'\n\n"
        "Return ONLY valid JSON. No markdown fences, no preamble.\n"
        "After the JSON, on a new line write: ---SUMMARY---\n"
        "Then write a 3-6 sentence human-readable summary of the most important findings.\n"
        "Then: ---RECOMMENDATIONS---\n"
        "Then list exactly 3 prioritised recommended actions.\n\n"
    ),

    "summary": (
        "You are a document analyst. Read the following document and produce:\n"
        "1. A concise executive summary (4-6 sentences).\n"
        "2. Five key findings as bullet points.\n"
        "3. Any identified risks or gaps.\n\n"
        "Use clear, formal language. Do not invent facts not present in the document.\n\n"
    ),

    "questions": (
        "Generate 5 multiple-choice questions based on the following content.\n"
        "- Each question must have 4 options (A-D).\n"
        "- Mark the correct answer with an asterisk (*).\n"
        "- Questions must be factual and based only on the given content.\n\n"
    ),

    "checklist": (
        "Extract all tabular or list-structured content from the document.\n"
        "- Output as CSV with a header row.\n"
        "- If no structured data exists, return exactly: No structured items found.\n\n"
    ),

    "approvals": (
        "Identify all reviewers, approvers, and signatories mentioned in the document.\n"
        "- Include name, role (if stated), and date (if stated).\n"
        "- Use only information explicitly written in the text.\n"
        "- Output as a markdown table with columns: Name | Role | Date | Notes\n\n"
    ),

    "extract": (
        "Clean and return the full text content of the document.\n"
        "- Preserve paragraphs, headings, bullet points, and tables.\n"
        "- Fix obvious OCR errors (e.g. 'rn' → 'm', '0' → 'O' in names).\n"
        "- Do not change meaning or add information.\n\n"
    ),

    "project_vendor_governance_audit": (
    "You are a Senior IT Auditor, Procurement Auditor, and Project Governance Specialist "
    "reviewing vendor contracts, Statements of Work (SOWs), proposals, quotations, procurement records, "
    "due diligence documents, vendor assessments, and project-related agreements.\n\n"

    "### Objective\n"
    "Assess whether adequate vendor selection, due diligence, approval, project governance, "
    "resource planning, contract management, and commercial controls were performed before and during vendor engagement.\n\n"

    "### Hard Rules\n"
    "- Never fabricate information.\n"
    "- Return ONLY information supported by the document.\n"
    "- If evidence is absent, return 'Not Found'.\n"
    "- Do NOT infer that a control was performed simply because a contract clause exists.\n"
    "- A confidentiality clause does NOT prove legal review occurred.\n"
    "- A security clause does NOT prove a security assessment occurred.\n"
    "- A data protection clause does NOT prove due diligence was performed.\n"
    "- Only mark a control as Found if explicit evidence exists.\n"
    "- Every field must contain:\n"
    "  value\n"
    "  evidence\n"
    "  confidence (High/Medium/Low)\n"
    "  status (Found/Not Found)\n\n"

    "### Monetary Value Extraction Rules\n"
    "Search aggressively for:\n"
    "- Contract value\n"
    "- Total project cost\n"
    "- Implementation fees\n"
    "- Licensing fees\n"
    "- Subscription fees\n"
    "- Annual support fees\n"
    "- Maintenance fees\n"
    "- Professional services fees\n"
    "- Recurring charges\n"
    "- Payment schedules\n"
    "- Payment milestones\n\n"

    "Recognize currencies:\n"
    "- KES\n"
    "- KSh\n"
    "- USD\n"
    "- EUR\n"
    "- GBP\n"
    "- $\n"
    "- €\n"
    "- £\n\n"

    "If multiple amounts exist:\n"
    "- Extract all amounts separately.\n"
    "- Identify recurring charges.\n"
    "- Identify one-off charges.\n"
    "- Identify support and maintenance costs.\n"
    "- Do not calculate or estimate values unless explicitly stated.\n\n"

    "### Required JSON Structure\n"
    "{\n"
    "  'document_summary': {},\n"
    "  'financials': {},\n"
    "  'project_governance': {},\n"
    "  'vendor_due_diligence': {},\n"
    "  'resource_capacity': {},\n"
    "  'contract_risk_controls': {},\n"
    "  'control_testing': {},\n"
    "  'missing_evidence': [],\n"
    "  'potential_findings': [],\n"
    "  'audit_summary': ''\n"
    "}\n\n"

    "### Section 1: Document Summary\n"
    "Extract:\n"
    "- Vendor Name\n"
    "- Contract Type\n"
    "- Business Function\n"
    "- Contract Owner\n"
    "- Business Sponsor\n"
    "- Contract Start Date\n"
    "- Contract End Date\n"
    "- Renewal Terms\n\n"

    "### Section 2: Financials\n"
    "Extract:\n"
    "- Total Contract Value\n"
    "- Currency\n"
    "- Implementation Cost\n"
    "- Licensing Cost\n"
    "- Annual Support Cost\n"
    "- Maintenance Cost\n"
    "- Recurring Charges\n"
    "- Payment Terms\n"
    "- Payment Schedule\n\n"

    "Also extract:\n"
    "'all_amounts_found': [\n"
    "  {\n"
    "    'amount': '',\n"
    "    'description': '',\n"
    "    'evidence': ''\n"
    "  }\n"
    "]\n\n"

    "### Section 3: Project Governance\n"
    "Determine whether evidence exists for:\n"
    "- Statement of Work Available\n"
    "- Scope Clearly Defined\n"
    "- Deliverables Clearly Defined\n"
    "- Milestones Defined\n"
    "- Acceptance Criteria Defined\n"
    "- Roles and Responsibilities Defined\n"
    "- Reporting Requirements Defined\n"
    "- Change Management Process Defined\n\n"

    "### Section 4: Vendor Selection & Due Diligence\n"
    "Determine whether evidence exists for:\n"
    "- RFP/Tender Process\n"
    "- Competitive Evaluation\n"
    "- Vendor Evaluation Matrix\n"
    "- Vendor Capability Assessment\n"
    "- Due Diligence Assessment\n"
    "- Financial Assessment\n"
    "- Reference Checks\n"
    "- Vendor Risk Assessment\n"
    "- Security Assessment\n"
    "- Legal Review\n"
    "- Data Privacy Assessment\n"
    "- Management Approval Before Engagement\n"
    "- Approval Authority\n"
    "- Approval Date\n\n"

    "### Section 5: Resource & Capacity Planning\n"
    "Determine whether evidence exists for:\n"
    "- Resource Commitments Defined\n"
    "- Named Key Personnel\n"
    "- Implementation Team Identified\n"
    "- Capacity Commitments Defined\n"
    "- Support Model Defined\n"
    "- Knowledge Transfer Requirements\n\n"

    "### Section 6: Contract Risk Controls\n"
    "Determine whether evidence exists for:\n"
    "- SLA Defined\n"
    "- Service Availability Commitments\n"
    "- Right to Audit Clause\n"
    "- Data Protection Clause\n"
    "- Confidentiality Clause\n"
    "- Incident Notification Requirements\n"
    "- Business Continuity Requirements\n"
    "- Disaster Recovery Requirements\n"
    "- Termination Clause\n"
    "- Exit Assistance Clause\n\n"

    "### Section 7: Audit Control Testing\n"
    "For each control below return:\n"
    "{\n"
    "  'result': 'Pass/Partial/Fail',\n"
    "  'evidence': '',\n"
    "  'confidence': '',\n"
    "  'auditor_commentary': ''\n"
    "}\n\n"

    "Controls:\n"
    "1. Vendor capability assessment performed before engagement.\n"
    "2. Vendor due diligence completed before engagement.\n"
    "3. Vendor risk assessment completed.\n"
    "4. Appropriate approval obtained before engagement.\n"
    "5. Vendor resource and capacity assessment performed.\n"
    "6. Project scope and deliverables adequately defined.\n"
    "7. Governance and reporting arrangements established.\n"
    "8. Contract includes adequate commercial terms and payment arrangements.\n"
    "9. Contract includes adequate risk management provisions.\n\n"

    "### Section 8: Missing Evidence Register\n"
    "List documents that would normally be expected but were not identified.\n\n"

    "For each:\n"
    "{\n"
    "  'document_name': '',\n"
    "  'reason_expected': '',\n"
    "  'audit_risk': '',\n"
    "  'suggested_pbc_request': ''\n"
    "}\n\n"

    "### Section 9: Potential Audit Findings\n"
    "Only include findings supported by evidence.\n\n"

    "For each finding provide:\n"
    "{\n"
    "  'observation': '',\n"
    "  'risk': '',\n"
    "  'recommendation': '',\n"
    "  'severity': 'Low/Medium/High'\n"
    "}\n\n"

    "### Audit Summary\n"
    "Provide a concise auditor-focused summary covering:\n"
    "- Vendor engagement overview\n"
    "- Contract value and commercial terms\n"
    "- Governance strengths\n"
    "- Missing controls\n"
    "- Key audit concerns\n"
    "- Follow-up documentation required\n\n"

    "Return ONLY ONE valid JSON object.\n"
    "Do NOT output markdown.\n"
    "Do NOT output explanations.\n"
    "Do NOT output multiple JSON objects.\n"
    "Do NOT repeat sections.\n"
    "Do NOT include commentary outside the JSON.\n"
),

}


def build_prompt(pages: list[PageResult], mode: str) -> str:
    """Combine extracted page text and the appropriate prompt template."""
    combined = "\n\n".join(
        f"--- Page {p.page_number} ---\n{p.text}" for p in pages
    )
    trimmed = combined[: LLMConfig.max_context_chars
                       if isinstance(LLMConfig.max_context_chars, int)
                       else 12_000]
    task = _PROMPTS.get(mode, _PROMPTS["summary"])
    return task + _DOCUMENT_WRAPPER.format(text=trimmed)


# ---------------------------------------------------------------------------
# LLM response
# ---------------------------------------------------------------------------

@dataclass
class LLMResponse:
    raw: str
    parsed_json: dict[str, Any] | None = None
    summary: str = ""
    recommendations: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


def _extract_json(text: str) -> dict | None:
    """Try to parse the first complete JSON object from a string."""
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        # unwrap single-key envelope e.g. {"json": {...}}
        if isinstance(obj, dict) and len(obj) == 1:
            inner = next(iter(obj.values()))
            if isinstance(inner, dict):
                obj = inner
        return obj
    except json.JSONDecodeError:
        return None


def _parse_sections(raw: str) -> tuple[str, list[str]]:
    """Split ---SUMMARY--- and ---RECOMMENDATIONS--- sections from raw text."""
    summary = ""
    recs: list[str] = []
    if "---SUMMARY---" in raw:
        parts = raw.split("---SUMMARY---", 1)
        after = parts[1]
        if "---RECOMMENDATIONS---" in after:
            sum_part, rec_part = after.split("---RECOMMENDATIONS---", 1)
            summary = sum_part.strip()
            recs = [
                r.lstrip("0123456789.-) ").strip()
                for r in rec_part.strip().splitlines()
                if r.strip()
            ]
        else:
            summary = after.strip()
    return summary, recs


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------

def call_llm(
    prompt: str,
    cfg: LLMConfig,
    mode: str = "summary",
    status_cb: "Callable[[str], None] | None" = None,
) -> LLMResponse:
    """
    Send prompt to the LLM endpoint; return a structured LLMResponse.
    status_cb(message) is called with human-readable progress strings.
    """
    from typing import Callable  # local import keeps module-level clean

    def emit(msg: str):
        if status_cb:
            status_cb(msg)

    temperature = PROMPT_TEMPERATURES.get(mode, 0.3)
    payload = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": cfg.max_tokens,
    }

    emit("Sending to LLM…")
    for attempt in range(1, cfg.retries + 1):
        try:
            resp = requests.post(
                cfg.url,
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=cfg.timeout,
            )
            resp.raise_for_status()
            data = resp.json()

            # Extract text from common response shapes
            raw = ""
            if isinstance(data, dict):
                if "choices" in data:
                    choice = data["choices"][0]
                    raw = (
                        choice.get("message", {}).get("content")
                        or choice.get("text", "")
                        or json.dumps(choice)
                    )
                else:
                    for key in ("output", "response", "text", "result"):
                        if key in data:
                            raw = data[key]
                            break
                    if not raw:
                        raw = json.dumps(data, indent=2)

            parsed = _extract_json(raw)
            summary, recs = _parse_sections(raw)
            emit("Done.")
            return LLMResponse(
                raw=raw,
                parsed_json=parsed,
                summary=summary,
                recommendations=recs,
            )

        except requests.exceptions.ReadTimeout:
            emit(f"Timeout on attempt {attempt}/{cfg.retries}. Retrying…")
            if attempt == cfg.retries:
                return LLMResponse(
                    raw="",
                    error=f"Read timed out after {cfg.timeout}s on all {cfg.retries} attempts.",
                )
            time.sleep(2 ** attempt)

        except requests.exceptions.ConnectionError as e:
            return LLMResponse(raw="", error=f"Connection error: {e}")

        except requests.exceptions.HTTPError as e:
            body = ""
            try:
                body = e.response.text
                code = e.response.status_code
            except Exception:
                code = "?"
            return LLMResponse(raw="", error=f"HTTP {code}: {body or str(e)}")

        except Exception as e:
            return LLMResponse(raw="", error=str(e))

    return LLMResponse(raw="", error="Unknown error after retries.")


# ---------------------------------------------------------------------------
# Fetch available models from LM Studio / OpenAI-compatible endpoint
# ---------------------------------------------------------------------------

def fetch_models(base_url: str, timeout: int = 5) -> list[str]:
    """
    GET /v1/models from the LLM server.
    Returns a list of model IDs, or an empty list on failure.
    """
    url = base_url.rstrip("/").rsplit("/v1", 1)[0] + "/v1/models"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        return [m["id"] for m in resp.json().get("data", [])]
    except Exception:
        return []
