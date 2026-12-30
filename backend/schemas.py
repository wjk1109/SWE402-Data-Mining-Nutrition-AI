"""Unified Pydantic request and response schemas for the Full-Stack Nutrition AI API."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator

class NutritionPredictRequest(BaseModel):
    product_name: Optional[str] = Field(default=None, description="Optional product name")
    pnns_groups_1: str = Field(
        default="unknown",
        description=(
            "Food category: Beverages, Cereals and potatoes, Composite foods, Fat and sauces, "
            "Fish Meat Eggs, Fruits and vegetables, Milk and dairy products, Salty snacks, "
            "Sugary snacks, or unknown"
        ),
    )
    energy_kcal_100g: Optional[float] = Field(default=None, ge=0, le=950, description="Energy in kcal / 100g")
    energy_kj_100g: Optional[float] = Field(default=None, ge=0, le=4000, description="Energy in kJ / 100g (auto-converted)")
    fat_100g: Optional[float] = Field(default=None, ge=0, le=100, description="Total fat (g / 100g)")
    saturated_fat_100g: Optional[float] = Field(default=None, ge=0, le=100, description="Saturated fat (g / 100g)")
    carbohydrates_100g: Optional[float] = Field(default=None, ge=0, le=100, description="Carbohydrates (g / 100g)")
    sugars_100g: Optional[float] = Field(default=None, ge=0, le=100, description="Total sugars (g / 100g)")
    fiber_100g: Optional[float] = Field(default=None, ge=0, le=100, description="Dietary fiber (g / 100g)")
    proteins_100g: Optional[float] = Field(default=None, ge=0, le=100, description="Proteins (g / 100g)")
    salt_100g: Optional[float] = Field(default=None, ge=0, le=100, description="Salt (g / 100g)")
    sodium_mg_100g: Optional[float] = Field(default=None, ge=0, le=40000, description="Sodium (mg / 100g, auto-converted)")
    additives_n: Optional[int] = Field(default=None, ge=0, le=50, description="Number of additives")
    nova_group: Optional[int] = Field(default=None, ge=0, le=4, description="NOVA group 1–4 (0 = unknown)")

    @model_validator(mode="after")
    def check_min_core_nutrients(self) -> "NutritionPredictRequest":
        core_provided = sum(
            v is not None
            for v in [
                self.energy_kcal_100g if self.energy_kcal_100g is not None else self.energy_kj_100g,
                self.sugars_100g,
                self.saturated_fat_100g,
                self.fat_100g,
                self.salt_100g if self.salt_100g is not None else self.sodium_mg_100g,
                self.proteins_100g,
            ]
        )
        if core_provided < 2:
            raise ValueError(
                "Please provide at least 2 core nutrition values (e.g., energy, sugars, saturated fat, salt/sodium, proteins)."
            )
        return self

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "product_name": "Chocolate Hazelnut Spread",
                    "pnns_groups_1": "Sugary snacks",
                    "energy_kcal_100g": 539,
                    "fat_100g": 30.9,
                    "saturated_fat_100g": 10.6,
                    "carbohydrates_100g": 57.5,
                    "sugars_100g": 56.3,
                    "fiber_100g": 3.4,
                    "proteins_100g": 6.3,
                    "salt_100g": 0.11,
                    "additives_n": 1,
                    "nova_group": 4,
                }
            ]
        }
    }

class NutritionPredictResponse(BaseModel):
    product_name: Optional[str] = None
    predicted_grade: str
    grade_description: str
    confidence: float
    probabilities: Dict[str, float]
    warnings: List[str] = Field(default_factory=list)
    positives: List[str] = Field(default_factory=list)
    imputed_fields: List[str] = Field(default_factory=list)
    data_completeness: float
    unit_conversions: List[str] = Field(default_factory=list)
    normalized_nutrition_100g: Dict[str, float]

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Nutrition guideline question (English or Chinese)")
    top_k: int = Field(default=4, ge=1, le=8)

    model_config = {
        "json_schema_extra": {
            "examples": [{"question": "What are the WHO daily limits for free sugars and salt?", "top_k": 4}]
        }
    }

class AskResponse(BaseModel):
    question: str
    answer: str
    citations: List[Dict[str, Any]]
    retrieved_chunks: List[Dict[str, Any]]
    llm_model: str
    embedding_model: str
    vector_backend: str

class Base64Image(BaseModel):
    mime_type: str = Field(default="image/png")
    data_base64: str

class AgentChatRequest(BaseModel):
    session_id: str = Field(default="user_001")
    message: str = Field(..., min_length=1)
    target_date: Optional[str] = Field(
        default=None, description="Optional YYYY-MM-DD chat date (defaults to today; past dates supported)"
    )
    images: Optional[List[Base64Image]] = None

class AgentChatResponse(BaseModel):
    session_id: str
    reply: str
    vision_extractions: List[Dict[str, Any]] = Field(default_factory=list)
    tool_trace: List[Dict[str, Any]] = Field(default_factory=list)
    citations: List[str] = Field(default_factory=list)
    pending_actions: List[Dict[str, Any]] = Field(default_factory=list)
    model_used: str
    storage_backend: str

class ResolveActionRequest(BaseModel):
    approve: bool = Field(..., description="True to approve this one-time action; False to reject/cancel it")

class DiaryCreateRequest(BaseModel):
    session_id: str = Field(default="user_001")
    product_name: str = Field(..., min_length=1)
    serving_size_g: float = Field(..., gt=0, le=5000)
    predicted_grade: str = Field(..., min_length=1, max_length=2)
    energy_kcal_100g: float = Field(..., ge=0, le=950)
    sugars_100g: float = Field(..., ge=0, le=100)
    saturated_fat_100g: float = Field(..., ge=0, le=100)
    salt_100g: float = Field(..., ge=0, le=100)
    proteins_100g: float = Field(default=0.0, ge=0, le=100)
    meal_label: str = Field(default="unspecified")
    entry_date: Optional[str] = Field(default=None, description="Optional YYYY-MM-DD date (defaults to today)")

class ShoppingItemCreateRequest(BaseModel):
    session_id: str = Field(default="user_001")
    product_name: str = Field(..., min_length=1)
    recommended_grade: str = Field(..., min_length=1, max_length=10)
    reason: str = Field(..., min_length=1)
    replaces_product: Optional[str] = None
    entry_date: Optional[str] = Field(default=None, description="Optional YYYY-MM-DD date (defaults to today)")
