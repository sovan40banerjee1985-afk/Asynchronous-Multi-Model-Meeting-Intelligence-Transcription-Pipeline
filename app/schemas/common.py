
# common Pydantic schema module, it defines reusable base models for database-object serialization and standardized API error responses

from __future__ import annotations

# Import Pydantic's base model and configuration utilities.
from pydantic import BaseModel, ConfigDict


# This class allows Pydantic to create response schemas directly from Python objects, inclusing ORM objects
class ORMModel(BaseModel):
    # Allows Pydantic to read values from object attributes,
    # not just dictionaries.
    model_config = ConfigDict(from_attributes=True)


class ErrorBody(BaseModel):
    # Machine-readable error identifier.
    # Example: "INVALID_CREDENTIALS"
    code: str

    # Human-readable explanation of the error.
    # Example: "Email or password is incorrect."
    message: str

    # Optional request ID used to trace a request in logs.
    request_id: str | None = None

    # Optional additional error information.
    # Can contain different Python data types.
    details: object | None = None


# this wraps ErrorBody inside an error property
class ErrorResponse(BaseModel):
    # Wraps the error information inside an "error" field.
    # Uses ErrorBody to validate the nested error structure.
    error: ErrorBody

# ConfigDict ---> Configs how a Pydantic model behaves
# from_attributes=True --> Allows validation using object attributes
# Nested schemas - > One Pydantic model can contain another Pydantic model

# ORMModel standardizes database-object conversion, while ErrorBody and ErrorResponse standardize how your MOM API communicates errors.