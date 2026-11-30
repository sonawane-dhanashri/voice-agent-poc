"""Render the system prompt and greeting for one call."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from string import Template

from voice_agent.config.tenants import Tenant

# Day first with the month as a word, so it cannot be misread as month/day.
_DATE_FORMAT = "%-d %B %Y"

# Hindi verbs carry gender; this tells the model which forms to use for itself.
_HINDI_SELF_REFERENCE = {
    "female": 'feminine verb forms for yourself, such as "कर सकती हूँ" and "बताती हूँ"',
    "male": 'masculine verb forms for yourself, such as "कर सकता हूँ" and "बताता हूँ"',
}


def format_spoken_date(value: date) -> str:
    """Render a date as it is said aloud, e.g. ``30 November 2026``."""
    return value.strftime(_DATE_FORMAT)


def _render(template_file: Path, tenant: Tenant, today: date) -> str:
    template = Template(template_file.read_text(encoding="utf-8"))
    # ``substitute``, not ``safe_substitute``: a misspelled placeholder fails
    # at startup instead of being read out to a caller.
    return template.substitute(
        agent_name=tenant.agent_name,
        hindi_self_reference=_HINDI_SELF_REFERENCE[tenant.agent_gender],
        company_name=tenant.display_name,
        support_hours=tenant.support_hours,
        reference_example=tenant.booking_reference_example,
        today=format_spoken_date(today),
    ).strip()


def render_system_prompt(prompt_file: Path, tenant: Tenant, today: date) -> str:
    return _render(prompt_file, tenant, today)


def render_greeting(greeting_file: Path, tenant: Tenant, today: date) -> str:
    return _render(greeting_file, tenant, today)
