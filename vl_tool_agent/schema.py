"""Pydantic models and JSON Schema for structured attraction extraction.

The CLI validates model output against :class:`ExtractionOutput`. Override with
``--schema-file`` to supply a custom JSON Schema while keeping the same prompt shape.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AttractionType = Literal["food", "event", "place"]
"""Row kind: dining POI, time-bounded happening, or general place of interest."""


class EventBlock(BaseModel):
    """Scheduling fields for ``type=event`` rows; usually null on food/place duplicates."""

    recurrence_pattern: str | None = Field(
        default=None,
        description="Repeat rule if recurring; null for one-time events.",
    )
    start_date: str | None = Field(default=None, description="ISO or explicit calendar date from evidence.")
    start_time: str | None = Field(default=None, description="Clock time from evidence; never inferred from start alone.")
    end_date: str | None = Field(default=None, description="End calendar date when explicitly stated.")
    end_time: str | None = Field(default=None, description="End clock time when explicitly stated.")


class Attraction(BaseModel):
    """One visitable or schedulable item extracted from media and optional web search."""

    type: AttractionType = Field(
        default="event",
        description="food = dining/food-first POI; event = scheduled happening; place = non-dining destination (museum, park, shop, landmark).",
    )
    title: str | None = Field(default=None, description="Display name or event title.")
    address: str | None = Field(default=None, description="Street or locality when known.")
    venue: str | None = Field(default=None, description="Hosting venue name when distinct from title.")
    description: str | None = Field(default=None, description="Short summary from caption, transcript, or search.")
    event: EventBlock | None = Field(default=None, description="Populated for events; null or sparse for food/place rows.")


class ExtractionOutput(BaseModel):
    """Top-level model response: a list of attraction rows."""

    attractions: list[Attraction] = Field(default_factory=list)


def default_json_schema() -> dict:
    """JSON Schema for guided decoding or prompt injection."""
    return ExtractionOutput.model_json_schema()
