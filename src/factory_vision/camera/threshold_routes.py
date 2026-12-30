"""Profile selection and persistent threshold controls for the camera station."""

import sqlite3
from decimal import Decimal, InvalidOperation
from math import isfinite

from ..domain import Category, CategoryThreshold


def _threshold_number(value) -> Decimal:
    if type(value) not in (str, int, Decimal):
        raise ValueError("Eşik ve belirsizlik payı sayı olmalı.")
    try:
        parsed = Decimal(value.strip().replace(",", ".") if isinstance(value, str) else value)
    except InvalidOperation as error:
        raise ValueError("Eşik ve belirsizlik payı sayı olmalı.") from error
    if not parsed.is_finite() or parsed < 0 or not isfinite(float(parsed)) or (parsed and not float(parsed)):
        raise ValueError("Eşik ve belirsizlik payı sonlu, sıfır veya pozitif olmalı.")
    return parsed


class ThresholdRoutes:
    def _inspection_model(self, query):
        profile = query.get("model_profile", ["configured"])[0]
        foreground = query.get("foreground", ["0"])[0]
        if foreground not in ("0", "1"):
            raise ValueError("Geçersiz kare seçimi veya zemin ayarı.")
        if profile in self.server.profiles:
            return self.server.profiles[profile][int(foreground)]
        raise ValueError("Orijinal MVTec modeli kullanılamıyor." if profile == "original_mvtec"
                         else "Geçersiz inceleme modeli profili.")

    def _threshold_settings(self, model):
        if model is None:
            return self._json(200, {"model_id": None, "categories": {}})
        try:
            overrides = self.server.inspections.threshold_overrides(model.identifier)
        except sqlite3.Error:
            return self._json(500, {"error": "Eşik ayarları okunamadı."})
        categories = {}
        for category, default in model.thresholds.items():
            active = overrides.get(category, default)
            categories[category.value] = {
                "tau": str(active.tau),
                "delta": str(active.delta),
                "default_tau": str(default.tau),
                "default_delta": str(default.delta),
                "review_min": str(active.tau - active.delta),
                "review_max": str(active.tau + active.delta),
                "custom": category in overrides,
            }
        return self._json(200, {"model_id": model.identifier, "categories": categories})

    def _save_threshold(self, model):
        if model is None:
            return self._json(409, {"error": "Eşik ayarlamak için bir model yüklenmeli."})
        try:
            body = self._read_json("Eşik", 2048, parse_float=Decimal)
            if not isinstance(body, dict):
                raise ValueError("Eşik isteği geçerli bir JSON nesnesi olmalı.")
            if body.get("model_id") != model.identifier:
                return self._json(409, {"error": "Etkin model değişti. Paneli yenileyip tekrar deneyin."})
            category = Category(body.get("category"))
            if category not in model.thresholds:
                raise ValueError("Seçilen kategori için eşik bulunamadı.")
            if body.get("reset") is True:
                self.server.inspections.reset_threshold(model.identifier, category)
            else:
                threshold = CategoryThreshold(_threshold_number(body.get("tau")), _threshold_number(body.get("delta")))
                self.server.inspections.set_threshold(model.identifier, category, threshold)
        except (ValueError, UnicodeError) as error:
            return self._json(400, {"error": str(error)})
        except sqlite3.Error:
            return self._json(500, {"error": "Eşik ayarları kaydedilemedi."})
        return self._threshold_settings(model)
