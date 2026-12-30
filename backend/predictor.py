"""LightGBM Nutri-Score predictor with unit conversion, category-median imputation & feature engineering."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd

from backend.schemas import NutritionPredictRequest, NutritionPredictResponse

BACKEND_ROOT = Path(__file__).resolve().parent
MODEL_PATH = BACKEND_ROOT / "models" / "food_nutriscore_lgbm.joblib"
STATS_PATH = BACKEND_ROOT / "models" / "imputation_stats.json"

GRADE_DESCRIPTIONS = {
    "A": "A - Highest Nutritional Quality (Healthiest choice)",
    "B": "B - Good Nutritional Quality",
    "C": "C - Moderate Nutritional Quality (Consume in moderation)",
    "D": "D - Low Nutritional Quality (Limit intake)",
    "E": "E - Lowest Nutritional Quality (High risk: sugar/fat/salt/calories)",
}

CATEGORY_ALIASES = {
    "beverage": "Beverages",
    "beverages": "Beverages",
    "drink": "Beverages",
    "drinks": "Beverages",
    "cereal": "Cereals and potatoes",
    "cereals": "Cereals and potatoes",
    "cereals and potatoes": "Cereals and potatoes",
    "bread": "Cereals and potatoes",
    "composite": "Composite foods",
    "composite foods": "Composite foods",
    "ready meal": "Composite foods",
    "fat": "Fat and sauces",
    "fat and sauces": "Fat and sauces",
    "sauce": "Fat and sauces",
    "sauces": "Fat and sauces",
    "meat": "Fish Meat Eggs",
    "fish": "Fish Meat Eggs",
    "fish meat eggs": "Fish Meat Eggs",
    "fruit": "Fruits and vegetables",
    "fruits": "Fruits and vegetables",
    "vegetables": "Fruits and vegetables",
    "fruits and vegetables": "Fruits and vegetables",
    "dairy": "Milk and dairy products",
    "milk": "Milk and dairy products",
    "milk and dairy products": "Milk and dairy products",
    "salty snack": "Salty snacks",
    "salty snacks": "Salty snacks",
    "chips": "Salty snacks",
    "sugary snack": "Sugary snacks",
    "sugary snacks": "Sugary snacks",
    "snack": "Sugary snacks",
    "snacks": "Sugary snacks",
    "dessert": "Sugary snacks",
    "sweet": "Sugary snacks",
}

class NutriScorePredictor:
    def __init__(self, model_path: Path = MODEL_PATH, stats_path: Path = STATS_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Trained model not found at {model_path}")
        if not stats_path.exists():
            raise FileNotFoundError(f"Imputation stats not found at {stats_path}")

        bundle = joblib.load(model_path)
        self.pipeline = bundle["pipeline"]
        self.features: List[str] = bundle["features"]
        self.grade_labels: List[str] = bundle.get("grade_labels", ["A", "B", "C", "D", "E"])

        with open(stats_path, "r", encoding="utf-8") as f:
            self.stats = json.load(f)
        self.valid_categories = set(self.stats["valid_categories"])

    def _normalize_category(self, raw_cat: str) -> str:
        if not raw_cat:
            return "unknown"
        if raw_cat in self.valid_categories:
            return raw_cat
        return CATEGORY_ALIASES.get(raw_cat.strip().lower(), "unknown")

    def _median_for(self, cat: str, col: str) -> float:
        val = self.stats["by_category"].get(cat, {}).get(col)
        if val is None:
            val = self.stats["global_median"][col]
        return float(val)

    def _prepare_row(
        self, req: NutritionPredictRequest
    ) -> Tuple[pd.DataFrame, List[str], List[str], float, Dict[str, float]]:
        cat = self._normalize_category(req.pnns_groups_1)
        imputed: List[str] = []
        conversions: List[str] = []

        energy_kcal = req.energy_kcal_100g
        if energy_kcal is None and req.energy_kj_100g is not None:
            energy_kcal = round(req.energy_kj_100g / 4.184, 2)
            conversions.append(f"energy_kj_100g ({req.energy_kj_100g} kJ) -> energy-kcal_100g ({energy_kcal} kcal)")

        salt_g = req.salt_100g
        if salt_g is None and req.sodium_mg_100g is not None:
            salt_g = round(req.sodium_mg_100g * 2.5 / 1000.0, 3)
            conversions.append(f"sodium_mg_100g ({req.sodium_mg_100g} mg) -> salt_100g ({salt_g} g)")

        raw_map: Dict[str, Any] = {
            "energy-kcal_100g": energy_kcal,
            "fat_100g": req.fat_100g,
            "saturated-fat_100g": req.saturated_fat_100g,
            "carbohydrates_100g": req.carbohydrates_100g,
            "sugars_100g": req.sugars_100g,
            "fiber_100g": req.fiber_100g,
            "proteins_100g": req.proteins_100g,
            "salt_100g": salt_g,
            "additives_n": req.additives_n,
        }

        supplied_count = sum(v is not None for v in raw_map.values()) + (1 if req.nova_group is not None else 0)
        completeness = round(supplied_count / 10.0, 2)

        filled: Dict[str, float] = {}
        for col, val in raw_map.items():
            if val is None:
                filled[col] = self._median_for(cat, col)
                imputed.append(col)
            else:
                filled[col] = float(val)

        if "fat_100g" in imputed and filled["fat_100g"] < filled["saturated-fat_100g"]:
            filled["fat_100g"] = filled["saturated-fat_100g"]
        if "saturated-fat_100g" in imputed and filled["saturated-fat_100g"] > filled["fat_100g"]:
            filled["saturated-fat_100g"] = round(filled["fat_100g"] * 0.35, 2)
        if "carbohydrates_100g" in imputed and filled["carbohydrates_100g"] < filled["sugars_100g"]:
            filled["carbohydrates_100g"] = filled["sugars_100g"]
        if "sugars_100g" in imputed and filled["sugars_100g"] > filled["carbohydrates_100g"]:
            filled["sugars_100g"] = round(filled["carbohydrates_100g"] * 0.5, 2)

        if req.nova_group is None:
            nova = 0
            imputed.append("nova_group")
        else:
            nova = int(req.nova_group)

        sat_fat_ratio = min(max(filled["saturated-fat_100g"] / (filled["fat_100g"] + 0.1), 0.0), 1.0)
        sugar_carb_ratio = min(max(filled["sugars_100g"] / (filled["carbohydrates_100g"] + 0.1), 0.0), 1.0)
        protein_energy_ratio = min(max(filled["proteins_100g"] / (filled["energy-kcal_100g"] / 100.0 + 0.5), 0.0), 25.0)
        fiber_carb_ratio = min(max(filled["fiber_100g"] / (filled["carbohydrates_100g"] + 0.1), 0.0), 1.0)
        unhealthy_load = filled["sugars_100g"] + 2.0 * filled["saturated-fat_100g"] + 10.0 * filled["salt_100g"]
        healthy_load = filled["proteins_100g"] + 2.0 * filled["fiber_100g"]
        is_beverage = 1 if cat == "Beverages" else 0

        row = {
            **filled,
            "nova_group": nova,
            "sat_fat_ratio": sat_fat_ratio,
            "sugar_carb_ratio": sugar_carb_ratio,
            "protein_energy_ratio": protein_energy_ratio,
            "fiber_carb_ratio": fiber_carb_ratio,
            "unhealthy_load": unhealthy_load,
            "healthy_load": healthy_load,
            "is_beverage": is_beverage,
            "pnns_groups_1": cat,
        }
        df_row = pd.DataFrame([row])[self.features]
        normalized = {k: round(float(v), 3) for k, v in filled.items()}
        normalized["nova_group"] = float(nova)
        return df_row, imputed, conversions, completeness, normalized

    @staticmethod
    def _traffic_light_signals(norm: Dict[str, float], is_beverage: bool) -> Tuple[List[str], List[str]]:
        warnings: List[str] = []
        positives: List[str] = []

        sugar_thr = 11.25 if is_beverage else 22.5
        if norm["sugars_100g"] > sugar_thr:
            warnings.append(f"High sugars ({norm['sugars_100g']}g / 100g > {sugar_thr}g red threshold)")
        elif norm["sugars_100g"] <= 5.0:
            positives.append(f"Low sugars ({norm['sugars_100g']}g / 100g)")

        if norm["saturated-fat_100g"] > 5.0:
            warnings.append(f"High saturated fat ({norm['saturated-fat_100g']}g / 100g > 5g red threshold)")
        elif norm["saturated-fat_100g"] <= 1.5:
            positives.append(f"Low saturated fat ({norm['saturated-fat_100g']}g / 100g)")

        if norm["salt_100g"] > 1.5:
            warnings.append(f"High salt ({norm['salt_100g']}g / 100g > 1.5g red threshold)")
        elif norm["salt_100g"] <= 0.3:
            positives.append(f"Low salt ({norm['salt_100g']}g / 100g)")

        if norm["energy-kcal_100g"] > 400:
            warnings.append(f"Energy-dense ({norm['energy-kcal_100g']} kcal / 100g)")

        if int(norm["nova_group"]) == 4:
            warnings.append("Ultra-processed food (NOVA Group 4)")
        elif int(norm["nova_group"]) == 1:
            positives.append("Unprocessed / minimally processed (NOVA Group 1)")

        if norm["proteins_100g"] >= 10.0:
            positives.append(f"High protein ({norm['proteins_100g']}g / 100g)")
        if norm["fiber_100g"] >= 6.0:
            positives.append(f"High dietary fiber ({norm['fiber_100g']}g / 100g)")

        return warnings, positives

    def predict(self, req: NutritionPredictRequest) -> NutritionPredictResponse:
        X_row, imputed, conversions, completeness, normalized = self._prepare_row(req)
        probs = self.pipeline.predict_proba(X_row)[0]
        pred_idx = int(probs.argmax())
        grade = self.grade_labels[pred_idx]
        prob_dict = {lbl: round(float(p), 4) for lbl, p in zip(self.grade_labels, probs)}

        warnings, positives = self._traffic_light_signals(
            normalized, is_beverage=(X_row["is_beverage"].iloc[0] == 1)
        )

        return NutritionPredictResponse(
            product_name=req.product_name,
            predicted_grade=grade,
            grade_description=GRADE_DESCRIPTIONS[grade],
            confidence=round(float(probs[pred_idx]), 4),
            probabilities=prob_dict,
            warnings=warnings,
            positives=positives,
            imputed_fields=imputed,
            data_completeness=completeness,
            unit_conversions=conversions,
            normalized_nutrition_100g=normalized,
        )
