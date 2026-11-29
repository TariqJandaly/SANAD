"""
Pipeline 1+2+3: Document Extraction Engine.

Uses Google Gemini Vision for document extraction.
"""
from __future__ import annotations

import io
import os
import re
import json
import logging
import warnings
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

import fitz  # PyMuPDF
from PIL import Image
import streamlit as st

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "1"
warnings.filterwarnings("ignore")
logging.getLogger("ppocr").setLevel(logging.ERROR)
logging.getLogger("paddle").setLevel(logging.ERROR)

logger = logging.getLogger(__name__)


def _resolve_api_key() -> Optional[str]:
    """Read Gemini API key from environment or Streamlit secrets."""
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        try:
            key = st.secrets.get("GOOGLE_API_KEY") or st.secrets.get("GEMINI_API_KEY")
        except Exception:
            key = None
    return key.strip() if isinstance(key, str) and key.strip() else None


@dataclass
class InverterInfo:
    model: Optional[str] = None
    manufacturer: Optional[str] = None
    capacity_kw: Optional[float] = None
    count: int = 1


@dataclass
class SLDExtraction:
    system_capacity_kw: Optional[float] = None
    inverter_model: Optional[str] = None
    inverter_manufacturer: Optional[str] = None
    inverter_count: Optional[int] = None
    inverter_capacity_kw: Optional[float] = None
    inverters: List[InverterInfo] = field(default_factory=list)
    modules_per_string: Optional[int] = None
    strings_per_mppt: Optional[int] = None
    total_strings: Optional[int] = None
    total_modules: Optional[int] = None
    dc_cable_size_mm2: Optional[float] = None
    ac_cable_size_mm2: Optional[float] = None
    dc_fuse_rating_a: Optional[float] = None
    ac_breaker_rating_a: Optional[float] = None
    pv_module_model: Optional[str] = None
    pv_module_power_w: Optional[float] = None
    confidence: float = 0.0
    source: str = "unknown"
    raw_text: str = ""
    notes: str = ""


@dataclass
class PVModuleExtraction:
    manufacturer: Optional[str] = None
    model: Optional[str] = None
    pmax_w: Optional[float] = None
    voc_v: Optional[float] = None
    isc_a: Optional[float] = None
    vmp_v: Optional[float] = None
    imp_a: Optional[float] = None
    temp_coeff_voc: Optional[float] = None
    temp_coeff_pmax: Optional[float] = None
    max_system_voltage_v: Optional[float] = None
    confidence: float = 0.0
    source: str = "unknown"
    notes: str = ""


@dataclass
class InverterExtraction:
    manufacturer: Optional[str] = None
    model: Optional[str] = None
    dc_max_voltage_v: Optional[float] = None
    mppt_voltage_min_v: Optional[float] = None
    mppt_voltage_max_v: Optional[float] = None
    mppt_count: Optional[int] = None
    strings_per_mppt: Optional[int] = None
    ac_rated_power_kw: Optional[float] = None
    max_efficiency: Optional[float] = None
    confidence: float = 0.0
    source: str = "unknown"
    notes: str = ""


@dataclass
class CableExtraction:
    dc_cable_size_mm2: Optional[float] = None
    ac_cable_size_mm2: Optional[float] = None
    dc_voltage_drop_percent: Optional[float] = None
    ac_voltage_drop_percent: Optional[float] = None
    total_voltage_drop_percent: Optional[float] = None
    confidence: float = 0.0
    notes: str = ""


@dataclass
class MergedExtraction:
    system_capacity_kw: Optional[float] = None
    location: Optional[str] = None
    tmin_c: Optional[float] = None
    tmax_c: Optional[float] = None
    module_model: Optional[str] = None
    module_pmax_w: Optional[float] = None
    module_voc_v: Optional[float] = None
    module_isc_a: Optional[float] = None
    module_vmp_v: Optional[float] = None
    module_imp_a: Optional[float] = None
    temp_coeff_voc: Optional[float] = None
    inverter_model: Optional[str] = None
    inverter_dc_max_voltage_v: Optional[float] = None
    inverter_mppt_min_v: Optional[float] = None
    inverter_mppt_max_v: Optional[float] = None
    inverter_ac_power_kw: Optional[float] = None
    mppt_count: Optional[int] = None
    modules_per_string: Optional[int] = None
    strings_per_mppt: Optional[int] = None
    total_strings: Optional[int] = None
    dc_cable_size_mm2: Optional[float] = None
    ac_cable_size_mm2: Optional[float] = None
    dc_voltage_drop_percent: Optional[float] = None
    ac_voltage_drop_percent: Optional[float] = None
    confidence: float = 0.0
    notes: str = ""


class GeminiVisionExtractor:
    """Uses Google Gemini for document extraction."""

    def __init__(self, model: str | None = None):
        env_model = os.getenv("GEMINI_MODEL")
        self.model = model or env_model or "gemini-2.5-flash"
        self.fallback_models = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]
        self._client = None

    def _get_client(self):
        if self._client is None:
            api_key = _resolve_api_key()
            if not api_key:
                raise ValueError("No GOOGLE_API_KEY found in environment or Streamlit Secrets")
            from google import genai
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _pdf_to_images(self, pdf_bytes: bytes, dpi: int = 200, max_pages: int = 3) -> List[bytes]:
        images = []
        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            zoom = dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)

            for page_idx in range(min(len(doc), max_pages)):
                page = doc.load_page(page_idx)
                pix = page.get_pixmap(matrix=matrix)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

                max_dim = 4096
                if img.width > max_dim or img.height > max_dim:
                    scale = min(max_dim / img.width, max_dim / img.height)
                    new_size = (int(img.width * scale), int(img.height * scale))
                    img = img.resize(new_size, Image.LANCZOS)

                buf = io.BytesIO()
                img.save(buf, format="PNG", optimize=True)
                images.append(buf.getvalue())

            doc.close()
        except Exception as e:
            logger.error(f"PDF to images failed: {e}")

        return images

    def _parse_json(self, text: str) -> dict:
        if not text:
            return {}

        json_match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1)
        else:
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                text = json_match.group(0)

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse JSON from: {text[:200]}")
            return {}

    def _to_int(self, value) -> Optional[int]:
        if value is None:
            return None
        try:
            return int(round(float(value)))
        except (ValueError, TypeError):
            return None

    def _call_gemini(self, prompt: str, images: List[bytes] = None) -> str:
        client = self._get_client()
        from google.genai import types

        contents = []
        if images:
            for img_bytes in images:
                contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))
        contents.append(prompt)

        models_to_try = [self.model] + [m for m in self.fallback_models if m != self.model]
        last_error = ""

        for model_name in models_to_try:
            for attempt in range(2):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                    )
                    if response and response.text:
                        return response.text
                except Exception as e:
                    last_error = str(e)
                    if "429" in last_error or "RESOURCE_EXHAUSTED" in last_error:
                        time.sleep(15)
                        continue
                    break

        raise RuntimeError(f"Gemini API failed: {last_error}")

    def extract_sld(self, pdf_bytes: bytes) -> SLDExtraction:
        result = SLDExtraction()
        images = self._pdf_to_images(pdf_bytes, dpi=250, max_pages=2)
        if not images:
            result.notes = "Failed to render PDF"
            return result

        prompt = """You are an expert solar PV engineer analyzing a Single Line Diagram (SLD).
Extract ALL technical specifications from this engineering drawing.
Return ONLY valid JSON:
{
    "system_capacity_kw": <number or null>,
    "inverter_model": "<exact model or null>",
    "inverter_manufacturer": "<company or null>",
    "inverter_count": <INTEGER or null>,
    "pv_module_model": "<exact model or null>",
    "pv_module_power_w": <number or null>,
    "modules_per_string": <INTEGER or null>,
    "strings_per_mppt": <INTEGER or null>,
    "total_strings": <INTEGER or null>,
    "total_modules": <INTEGER or null>,
    "dc_cable_size_mm2": <number or null>,
    "ac_cable_size_mm2": <number or null>,
    "confidence": <0.0 to 1.0>,
    "notes": "<observations>"
}"""

        response = self._call_gemini(prompt, images)
        data = self._parse_json(response)
        if not data:
            result.notes = "Gemini returned no parseable data"
            return result

        result.system_capacity_kw = data.get("system_capacity_kw")
        result.inverter_model = data.get("inverter_model")
        result.inverter_manufacturer = data.get("inverter_manufacturer")
        result.inverter_count = self._to_int(data.get("inverter_count"))
        result.inverter_capacity_kw = data.get("inverter_capacity_kw")
        result.pv_module_model = data.get("pv_module_model")
        result.pv_module_power_w = data.get("pv_module_power_w")
        result.modules_per_string = self._to_int(data.get("modules_per_string"))
        result.strings_per_mppt = self._to_int(data.get("strings_per_mppt"))
        result.total_strings = self._to_int(data.get("total_strings"))
        result.total_modules = self._to_int(data.get("total_modules"))
        result.dc_cable_size_mm2 = data.get("dc_cable_size_mm2")
        result.ac_cable_size_mm2 = data.get("ac_cable_size_mm2")
        result.confidence = data.get("confidence", 0.8)
        result.notes = data.get("notes", "")
        result.source = "gemini_vision"
        return result

    def extract_pv_datasheet(self, pdf_bytes: bytes) -> PVModuleExtraction:
        result = PVModuleExtraction()
        images = self._pdf_to_images(pdf_bytes, dpi=250, max_pages=2)
        if not images:
            result.notes = "Failed to render PDF"
            return result

        prompt = """You are an expert solar PV engineer analyzing a PV module datasheet.
Extract the electrical specifications at STC (1000W/m², 25°C, AM1.5).
Return temp coefficients as numbers like -0.29 (not -0.0029).
Return ONLY valid JSON:
{
    "manufacturer": "<company name or null>",
    "model": "<full model number or null>",
    "pmax_w": <Watts as number>,
    "voc_v": <Volts as number>,
    "isc_a": <Amps as number>,
    "vmp_v": <Volts as number>,
    "imp_a": <Amps as number>,
    "temp_coeff_voc": <number like -0.29>,
    "temp_coeff_pmax": <number like -0.35>,
    "max_system_voltage_v": <Volts as number>,
    "confidence": <0.0 to 1.0>,
    "notes": "<observations>"
}"""

        response = self._call_gemini(prompt, images)
        data = self._parse_json(response)
        if not data:
            result.notes = "Gemini returned no parseable data"
            return result

        result.manufacturer = data.get("manufacturer")
        result.model = data.get("model")
        result.pmax_w = data.get("pmax_w")
        result.voc_v = data.get("voc_v")
        result.isc_a = data.get("isc_a")
        result.vmp_v = data.get("vmp_v")
        result.imp_a = data.get("imp_a")
        result.temp_coeff_voc = data.get("temp_coeff_voc")
        result.temp_coeff_pmax = data.get("temp_coeff_pmax")
        result.max_system_voltage_v = data.get("max_system_voltage_v")
        result.confidence = data.get("confidence", 0.8)
        result.notes = data.get("notes", "")
        result.source = "gemini_vision"

        if result.voc_v and result.vmp_v and result.voc_v < result.vmp_v:
            result.voc_v, result.vmp_v = result.vmp_v, result.voc_v
        if result.isc_a and result.imp_a and result.isc_a < result.imp_a:
            result.isc_a, result.imp_a = result.imp_a, result.isc_a

        return result

    def extract_inverter_datasheet(self, pdf_bytes: bytes) -> InverterExtraction:
        result = InverterExtraction()
        images = self._pdf_to_images(pdf_bytes, dpi=250, max_pages=2)
        if not images:
            result.notes = "Failed to render PDF"
            return result

        prompt = """You are an expert solar PV engineer analyzing an inverter datasheet.
Extract the DC input and AC output specifications.
Return ONLY valid JSON:
{
    "manufacturer": "<company name or null>",
    "model": "<full model number or null>",
    "dc_max_voltage_v": <Volts as number>,
    "mppt_voltage_min_v": <Volts as number>,
    "mppt_voltage_max_v": <Volts as number>,
    "mppt_count": <INTEGER number>,
    "strings_per_mppt": <INTEGER number>,
    "ac_rated_power_kw": <kW as number>,
    "max_efficiency": <percent as number like 98.6>,
    "confidence": <0.0 to 1.0>,
    "notes": "<observations>"
}"""

        response = self._call_gemini(prompt, images)
        data = self._parse_json(response)
        if not data:
            result.notes = "Gemini returned no parseable data"
            return result

        result.manufacturer = data.get("manufacturer")
        result.model = data.get("model")
        result.dc_max_voltage_v = data.get("dc_max_voltage_v")
        result.mppt_voltage_min_v = data.get("mppt_voltage_min_v")
        result.mppt_voltage_max_v = data.get("mppt_voltage_max_v")
        result.mppt_count = self._to_int(data.get("mppt_count"))
        result.strings_per_mppt = self._to_int(data.get("strings_per_mppt"))
        result.ac_rated_power_kw = data.get("ac_rated_power_kw")
        result.max_efficiency = data.get("max_efficiency")
        result.confidence = data.get("confidence", 0.8)
        result.notes = data.get("notes", "")
        result.source = "gemini_vision"
        return result


class CableExtractor:
    """Extracts data from cable sizing Excel files."""

    def extract(self, df) -> CableExtraction:
        result = CableExtraction()
        if df is None or (hasattr(df, 'empty') and df.empty):
            result.notes = "No DataFrame provided"
            return result

        try:
            df.columns = [str(c) for c in df.columns]
            for col in df.columns:
                col_lower = col.lower()
                if "dc" in col_lower and "voltage" in col_lower and "drop" in col_lower:
                    vals = df[col].dropna()
                    if len(vals) > 0:
                        result.dc_voltage_drop_percent = float(vals.max())
                if "ac" in col_lower and "voltage" in col_lower and "drop" in col_lower:
                    vals = df[col].dropna()
                    if len(vals) > 0:
                        result.ac_voltage_drop_percent = float(vals.max())
                if "vd%" in col_lower or "voltage drop(%)" in col_lower:
                    vals = df[col].dropna()
                    if len(vals) > 0:
                        max_vd = float(vals.max())
                        if result.ac_voltage_drop_percent is None:
                            result.ac_voltage_drop_percent = max_vd

            if result.dc_voltage_drop_percent and result.ac_voltage_drop_percent:
                result.total_voltage_drop_percent = (
                    result.dc_voltage_drop_percent + result.ac_voltage_drop_percent
                )
            elif result.ac_voltage_drop_percent:
                result.total_voltage_drop_percent = result.ac_voltage_drop_percent

            result.confidence = 0.8 if result.ac_voltage_drop_percent else 0.3
            result.notes = "Extracted from Excel"
        except Exception as e:
            result.notes = f"Extraction error: {str(e)}"

        return result


class OCRExtractor:
    """Extract text using PaddleOCR (fallback)."""

    def __init__(self, timeout: int = 60):
        self.timeout = timeout
        self._ocr = None

    def _get_ocr(self):
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
                self._ocr = PaddleOCR(use_angle_cls=True, lang="en")
            except Exception as e:
                logger.warning(f"PaddleOCR init failed: {e}")
        return self._ocr

    def _pdf_to_images(self, pdf_bytes: bytes, dpi: int = 200) -> List[Image.Image]:
        images = []
        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            zoom = dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)
            for page_idx in range(min(len(doc), 3)):
                page = doc.load_page(page_idx)
                pix = page.get_pixmap(matrix=matrix)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                images.append(img)
            doc.close()
        except Exception as e:
            logger.error(f"PDF to images failed: {e}")
        return images

    def extract_text(self, pdf_bytes: bytes) -> str:
        ocr = self._get_ocr()
        if ocr is None:
            return ""
        images = self._pdf_to_images(pdf_bytes, dpi=200)
        if not images:
            return ""
        all_text = []

        def ocr_single_image(img: Image.Image) -> str:
            try:
                import numpy as np
                arr = np.array(img.convert("RGB"))
                result = ocr.ocr(arr)
                if result and result[0]:
                    return " ".join([line[1][0] for line in result[0] if line[1]])
            except Exception:
                pass
            return ""

        with ThreadPoolExecutor(max_workers=1) as executor:
            for img in images:
                try:
                    future = executor.submit(ocr_single_image, img)
                    text = future.result(timeout=self.timeout)
                    if text:
                        all_text.append(text)
                except Exception:
                    pass

        return "\n".join(all_text)


class AIMergeEngine:
    """Merges OCR and Vision results using AI."""

    def __init__(self, model: str = "gemini-2.5-flash"):
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            api_key = _resolve_api_key()
            if api_key:
                from google import genai
                self._client = genai.Client(api_key=api_key)
        return self._client

    def _call_ai(self, prompt: str) -> str:
        client = self._get_client()
        if not client:
            return ""
        try:
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
            return response.text
        except Exception:
            return ""

    def _parse_json(self, text: str) -> dict:
        json_match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
        if json_match:
            text = json_match.group(1)
        else:
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                text = json_match.group(0)
        try:
            return json.loads(text)
        except Exception:
            return {}

    def merge_pv_extractions(self, ocr_text: str, vision_result: PVModuleExtraction) -> PVModuleExtraction:
        if not ocr_text or vision_result.confidence > 0.8:
            return vision_result
        prompt = f"Merge OCR text:\n{ocr_text[:2000]}\nwith Vision:\nModel:{vision_result.model}, Voc:{vision_result.voc_v}, Pmax:{vision_result.pmax_w}. Return JSON."
        response = self._call_ai(prompt)
        data = self._parse_json(response)
        if data:
            vision_result.model = data.get("model") or vision_result.model
            vision_result.pmax_w = data.get("pmax_w") or vision_result.pmax_w
            vision_result.voc_v = data.get("voc_v") or vision_result.voc_v
            vision_result.isc_a = data.get("isc_a") or vision_result.isc_a
            vision_result.vmp_v = data.get("vmp_v") or vision_result.vmp_v
            vision_result.imp_a = data.get("imp_a") or vision_result.imp_a
            vision_result.temp_coeff_voc = data.get("temp_coeff_voc") or vision_result.temp_coeff_voc
            vision_result.source = "merged_ocr_vision"
        return vision_result


def validate_extraction(merged: MergedExtraction) -> MergedExtraction:
    if merged.temp_coeff_voc is not None:
        tc = merged.temp_coeff_voc
        if tc > 0:
            tc = -abs(tc)
        if abs(tc) > 1:
            tc = tc / 100.0
        merged.temp_coeff_voc = tc
    return merged


def merge_extractions(
    sld: SLDExtraction,
    pv_module: PVModuleExtraction,
    inverter: InverterExtraction,
    cables: CableExtraction,
    location: str,
    tmin: float,
    tmax: float,
) -> MergedExtraction:
    merged = MergedExtraction()
    merged.location = location or getattr(sld, "location", None)
    merged.tmin_c = tmin if tmin is not None else getattr(sld, "tmin_c", None)
    merged.tmax_c = tmax if tmax is not None else getattr(sld, "tmax_c", None)

    merged.module_model = getattr(pv_module, "model", None) or getattr(sld, "pv_module_model", None)
    merged.module_pmax_w = getattr(pv_module, "pmax_w", None) or getattr(sld, "pv_module_power_w", None)
    merged.module_voc_v = getattr(pv_module, "voc_v", None)
    merged.module_isc_a = getattr(pv_module, "isc_a", None)
    merged.module_vmp_v = getattr(pv_module, "vmp_v", None)
    merged.module_imp_a = getattr(pv_module, "imp_a", None)

    temp_coeff = getattr(pv_module, "temp_coeff_voc", None)
    if temp_coeff is not None:
        try:
            tc = float(temp_coeff)
            if abs(tc) > 0.05:
                tc = tc / 100.0
            merged.temp_coeff_voc = tc
        except Exception:
            merged.temp_coeff_voc = None

    merged.inverter_model = getattr(inverter, "model", None) or getattr(sld, "inverter_model", None)
    merged.inverter_dc_max_voltage_v = getattr(inverter, "dc_max_voltage_v", None)
    merged.inverter_mppt_min_v = getattr(inverter, "mppt_voltage_min_v", None)
    merged.inverter_mppt_max_v = getattr(inverter, "mppt_voltage_max_v", None)
    merged.inverter_ac_power_kw = getattr(inverter, "ac_rated_power_kw", None) or getattr(sld, "inverter_capacity_kw", None)
    merged.mppt_count = getattr(inverter, "mppt_count", None) or getattr(sld, "inverter_count", None)

    merged.modules_per_string = getattr(sld, "modules_per_string", None)
    merged.strings_per_mppt = getattr(sld, "strings_per_mppt", None) or getattr(inverter, "strings_per_mppt", None)
    merged.total_strings = getattr(sld, "total_strings", None)

    merged.dc_cable_size_mm2 = getattr(cables, "dc_cable_size_mm2", None) or getattr(sld, "dc_cable_size_mm2", None)
    merged.ac_cable_size_mm2 = getattr(cables, "ac_cable_size_mm2", None) or getattr(sld, "ac_cable_size_mm2", None)
    merged.dc_voltage_drop_percent = getattr(cables, "dc_voltage_drop_percent", None)
    merged.ac_voltage_drop_percent = getattr(cables, "ac_voltage_drop_percent", None)

    merged.system_capacity_kw = getattr(sld, "system_capacity_kw", None) or merged.inverter_ac_power_kw

    confs = [float(s.confidence) for s in (sld, pv_module, inverter, cables) if getattr(s, "confidence", None) is not None]
    merged.confidence = sum(confs) / len(confs) if confs else 0.0
    merged.notes = " | ".join([o.notes for o in (sld, pv_module, inverter, cables) if o and getattr(o, "notes", "")])

    if merged.temp_coeff_voc is not None and abs(merged.temp_coeff_voc) > 0.05:
        merged.temp_coeff_voc = merged.temp_coeff_voc / 100.0

    return merged


def run_full_extraction(
    pdf_bytes: bytes,
    doc_type: str,
    use_ocr: bool = False,
    ocr_timeout: int = 45,
) -> Union[SLDExtraction, PVModuleExtraction, InverterExtraction]:
    api_key = _resolve_api_key()
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found. Please set it in Streamlit Secrets.")

    extractor = GeminiVisionExtractor()

    if doc_type == "sld":
        result = extractor.extract_sld(pdf_bytes)
    elif doc_type == "pv":
        result = extractor.extract_pv_datasheet(pdf_bytes)
    elif doc_type == "inverter":
        result = extractor.extract_inverter_datasheet(pdf_bytes)
    else:
        raise ValueError(f"Unknown doc_type: {doc_type}")

    if use_ocr and result.confidence < 0.7:
        try:
            ocr_text = OCRExtractor(timeout=ocr_timeout).extract_text(pdf_bytes)
            if ocr_text and doc_type == "pv":
                result = AIMergeEngine().merge_pv_extractions(ocr_text, result)
        except Exception as e:
            logger.warning(f"OCR failed: {e}")

    return result
