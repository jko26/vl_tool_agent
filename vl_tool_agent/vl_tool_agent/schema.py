"""Default extraction target aligned with .cursor/plans/vllm_target_schema_iteration.md."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AttractionType = Literal["food", "event", "place"]


class EventBlock(BaseModel):
    recurrence_pattern: str | None = Field(
        default=None,
        description="Repeat rule if recurring; null for one-time events.",
    )
    start_date: str | None = None
    start_time: str | None = None
    end_date: str | None = None
    end_time: str | None = None


class Attraction(BaseModel):
    type: AttractionType = Field(
        default="event",
        description="food = dining/food-first POI; event = scheduled happening; place = non-dining destination (museum, park, shop, landmark).",
    )
    title: str | None = None
    address: str | None = None
    venue: str | None = None
    description: str | None = None
    event: EventBlock = Field(default_factory=EventBlock)


class ExtractionOutput(BaseModel):
    attractions: list[Attraction] = Field(default_factory=list)


def default_json_schema() -> dict:
    """JSON Schema for guided decoding or prompt injection."""
    return ExtractionOutput.model_json_schema()
