"""FastAPI server for Spend Outlier Tracker."""

from __future__ import annotations

import datetime as dt
import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from analytics import (
    SensitivityMode,
    annotate_outliers,
    auto_categorize,
    compute_budget_status,
    get_dashboard_payload,
    get_transactions_payload,
)
from auth import (
    create_access_token,
    get_current_user,
    hash_password,
    public_user_dict,
    verify_password,
)
from db import (
    clear_user_transactions,
    create_user,
    delete_user_transaction,
    ensure_db_initialized,
    get_db_backend_name,
    get_user_by_email,
    init_db,
    insert_transaction,
    insert_transactions_bulk,
    list_user_transactions,
    ping_db,
    update_user_budget,
)
from generate_data import generate_expenses_csv


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Spend Outlier Tracker API",
    description="FastAPI + Pandas + NumPy personal expense analytics & outlier detection backend",
    version="2.0.0",
    lifespan=lifespan,
)

allowed_origins_raw = os.getenv("ALLOWED_ORIGINS", "*").strip()
allowed_origins = (
    ["*"]
    if not allowed_origins_raw or allowed_origins_raw == "*"
    else [o.strip() for o in allowed_origins_raw.split(",") if o.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SignUpRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=3, max_length=160)
    password: str = Field(..., min_length=6, max_length=128)
    monthly_budget: float = Field(default=15000, ge=500, allow_inf_nan=False)

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Name must be at least 2 characters")
        return cleaned

    @field_validator("email")
    @classmethod
    def clean_email(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if "@" not in cleaned or "." not in cleaned.split("@")[-1]:
            raise ValueError("Enter a valid email address")
        return cleaned


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def clean_email(cls, value: str) -> str:
        return value.strip().lower()


class BudgetUpdateRequest(BaseModel):
    monthly_budget: float = Field(..., ge=500, allow_inf_nan=False)


class TransactionCreate(BaseModel):
    amount: float = Field(..., gt=0, allow_inf_nan=False, description="Transaction amount in INR")
    merchant: str = Field(..., min_length=1, max_length=120)
    category: Optional[str] = Field(default=None, description="Optional category or 'Auto'")
    date: Optional[str] = Field(default=None, description="ISO YYYY-MM-DD date")

    @field_validator("merchant")
    @classmethod
    def validate_merchant(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Merchant name cannot be empty")
        return cleaned

    @field_validator("date")
    @classmethod
    def validate_date(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        cleaned = value.strip()
        try:
            dt.date.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError("Date must be in YYYY-MM-DD format") from exc
        return cleaned


@app.get("/health")
def health_check():
    ping_db()
    return {
        "status": "ok",
        "service": "spend-outlier-tracker",
        "db_backend": get_db_backend_name(),
    }


@app.post("/auth/signup")
def signup(payload: SignUpRequest):
    ensure_db_initialized()
    existing = get_user_by_email(payload.email)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user_id = f"usr_{uuid.uuid4().hex[:12]}"
    created = create_user(
        user_id=user_id,
        name=payload.name,
        email=payload.email,
        password_hash=hash_password(payload.password),
        monthly_budget=payload.monthly_budget,
    )
    token = create_access_token(user_id)
    return {
        "token": token,
        "user": public_user_dict(created),
    }


@app.post("/auth/login")
def login(payload: LoginRequest):
    ensure_db_initialized()
    user = get_user_by_email(payload.email)
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    token = create_access_token(user["id"])
    return {
        "token": token,
        "user": public_user_dict(user),
    }


@app.get("/auth/me")
def read_me(current_user: dict = Depends(get_current_user)):
    return {"user": public_user_dict(current_user)}


@app.patch("/auth/budget")
def patch_budget(
    payload: BudgetUpdateRequest,
    current_user: dict = Depends(get_current_user),
):
    updated = update_user_budget(current_user["id"], payload.monthly_budget)
    if not updated:
        raise HTTPException(status_code=404, detail="Account not found")
    return {"user": public_user_dict(updated)}


@app.get("/dashboard")
def read_dashboard(
    sensitivity: SensitivityMode = Query(default="standard"),
    current_user: dict = Depends(get_current_user),
):
    df = list_user_transactions(current_user["id"])
    return get_dashboard_payload(
        df,
        sensitivity=sensitivity,
        monthly_budget=current_user["monthly_budget"],
    )


@app.get("/transactions")
def read_transactions(
    limit: int = Query(default=30, ge=1, le=200),
    sensitivity: SensitivityMode = Query(default="standard"),
    current_user: dict = Depends(get_current_user),
):
    df = list_user_transactions(current_user["id"])
    return get_transactions_payload(df, limit=limit, sensitivity=sensitivity)


@app.post("/transactions")
def create_transaction(
    payload: TransactionCreate,
    sensitivity: SensitivityMode = Query(default="standard"),
    current_user: dict = Depends(get_current_user),
):
    user_id = current_user["id"]
    tx_id = f"tx_{uuid.uuid4().hex[:10]}"
    tx_date = (
        payload.date.strip()
        if payload.date and payload.date.strip()
        else dt.date.today().isoformat()
    )
    resolved_category = auto_categorize(payload.merchant, payload.category)

    insert_transaction(
        user_id=user_id,
        tx_id=tx_id,
        date=tx_date,
        amount=payload.amount,
        merchant=payload.merchant,
        category=resolved_category,
    )

    updated = list_user_transactions(user_id)
    annotated, _ = annotate_outliers(updated, sensitivity=sensitivity)
    saved_row = annotated.loc[annotated["id"] == tx_id].iloc[0]
    outlier_alert = bool(saved_row["is_outlier"])
    explanation_val = None if pd.isna(saved_row["explanation"]) else str(saved_row["explanation"])

    budget_info = compute_budget_status(updated, current_user["monthly_budget"])
    budget_alert = bool(budget_info["budget_alert"])
    budget_message = budget_info["budget_message"]

    tx_response = {
        "id": str(saved_row["id"]),
        "date": str(saved_row["date"]),
        "amount": round(float(saved_row["amount"]), 2),
        "merchant": str(saved_row["merchant"]),
        "category": str(saved_row["category"]),
        "is_outlier": outlier_alert,
        "percent_above_avg": float(saved_row["percent_above_avg"]),
        "threshold_used": float(saved_row["threshold_used"]),
        "category_avg": float(saved_row["category_avg"]),
        "explanation": explanation_val,
    }

    if explanation_val and budget_message:
        combined_message = f"{explanation_val}\n\n{budget_message}"
    elif explanation_val:
        combined_message = explanation_val
    elif budget_message:
        combined_message = budget_message
    else:
        combined_message = f"Saved ₹{tx_response['amount']:,.0f} under {resolved_category}."

    return {
        "transaction": tx_response,
        "outlier_alert": outlier_alert,
        "budget_alert": budget_alert,
        "budget_message": budget_message,
        "message": combined_message,
    }


@app.post("/transactions/seed-sample")
def seed_sample_transactions(current_user: dict = Depends(get_current_user)):
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_csv = os.path.join(tmpdir, "seed.csv")
        sample_df = generate_expenses_csv(output_path=tmp_csv)
    rows = []
    for row in sample_df.to_dict("records"):
        rows.append(
            {
                "id": f"tx_{uuid.uuid4().hex[:10]}",
                "date": row["date"],
                "amount": row["amount"],
                "merchant": row["merchant"],
                "category": row["category"],
            }
        )
    inserted = insert_transactions_bulk(current_user["id"], rows)
    return {"seeded": inserted}


@app.delete("/transactions/{tx_id}")
def delete_transaction(
    tx_id: str,
    current_user: dict = Depends(get_current_user),
):
    deleted = delete_user_transaction(current_user["id"], tx_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return {"deleted": True, "id": tx_id}


@app.delete("/transactions")
def clear_transactions(current_user: dict = Depends(get_current_user)):
    deleted_count = clear_user_transactions(current_user["id"])
    return {"cleared": True, "deleted_count": deleted_count}


@app.get("/export/csv", response_class=PlainTextResponse)
def export_csv(current_user: dict = Depends(get_current_user)):
    df = list_user_transactions(current_user["id"])
    return df.to_csv(index=False)
