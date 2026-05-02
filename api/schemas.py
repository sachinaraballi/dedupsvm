"""Pydantic v2 request/response schemas for the SVM deduplication API."""

from pydantic import BaseModel, Field


class PersonRecord(BaseModel):
    """
    A person record as submitted to the API.
    Mirrors the fields used by the FEBRL4 training dataset.
    All fields are optional — the model handles missing values explicitly
    via its missing-value indicator features.
    """
    full_name:     str | None = Field(None, examples=["Jessica Taylor"])
    date_of_birth: str | None = Field(None, examples=["19850312"],
                                      description="YYYYMMDD or YYYY-MM-DD format")
    identifier:    str | None = Field(None, examples=["ab123cd45"],
                                      description="Social security ID or national identifier")
    address:       str | None = Field(None, examples=["12 Oak Street Springfield VIC 3000"])


class PredictRequest(BaseModel):
    record_a: PersonRecord
    record_b: PersonRecord


class PredictResponse(BaseModel):
    is_duplicate:          bool
    duplicate_probability: float  = Field(..., ge=0.0, le=1.0)
    threshold_used:        float  = Field(..., description="Tuned decision threshold from training")
    features:              dict[str, float]
    request_id:            str
    timestamp:             str


class LogEntry(BaseModel):
    """
    A single prediction log entry — schema is kept loose (dict for records)
    so that the API handles log entries regardless of which record fields
    were submitted (not all callers will send all 4 fields).
    """
    request_id:            str
    timestamp:             str
    record_a:              dict
    record_b:              dict
    is_duplicate:          bool
    duplicate_probability: float
    threshold_used:        float = 0.5  # default for backwards compatibility
    features:              dict[str, float]


class LogsResponse(BaseModel):
    total:   int
    limit:   int
    offset:  int
    entries: list[LogEntry]


class HealthResponse(BaseModel):
    status:          str
    model_loaded:    bool
    threshold:       float | None = None
    training_date:   str | None   = None
    test_f1:         float | None = None
    test_roc_auc:    float | None = None
    version:         str = "2.0.0"
