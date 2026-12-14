"""Small client for the DIGIS GEOROC 2.0 API."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import requests


DEFAULT_GEOROC_API = "https://api-test.georoc.eu/api/v1"


class GeoRocAPIError(RuntimeError):
    """Safe, user-facing GEOROC API error without credential contents."""


def _request_json(base_url: str, endpoint: str, api_key: str, params: dict | None = None) -> dict:
    url = f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"
    try:
        response = requests.get(
            url,
            headers={"accept": "application/json", "DIGIS-API-ACCESSKEY": api_key},
            params=params,
            timeout=(8, 45),
        )
    except requests.RequestException as exc:
        raise GeoRocAPIError(f"Could not reach the GEOROC API ({exc.__class__.__name__}). Check the API URL and network connection.") from None

    if response.status_code in (401, 403):
        raise GeoRocAPIError("GEOROC rejected the access key. Check that it is active and issued for this API environment.")
    if not response.ok:
        raise GeoRocAPIError(f"GEOROC API returned HTTP {response.status_code}. Check the filters and API status.")
    try:
        payload = response.json()
    except ValueError:
        raise GeoRocAPIError("GEOROC returned a response that was not valid JSON.") from None
    if not isinstance(payload, dict):
        raise GeoRocAPIError("GEOROC returned an unexpected response structure.")
    return payload


def search_samples(api_key: str, filters: dict[str, Any], base_url: str = DEFAULT_GEOROC_API) -> dict:
    """Search sample metadata using the documented queries/samples route."""
    if not api_key or not api_key.strip():
        raise GeoRocAPIError("Enter your GEOROC access key first.")
    params = {key: value for key, value in filters.items() if value is not None and value != ""}
    return _request_json(base_url, "queries/samples", api_key.strip(), params)


def fetch_measurements(api_key: str, sample_ids: list[Any], base_url: str = DEFAULT_GEOROC_API) -> pd.DataFrame:
    """Fetch full measurements for selected sample IDs and make a wide table."""
    if not api_key or not api_key.strip():
        raise GeoRocAPIError("Enter your GEOROC access key first.")
    rows = []
    for sample_id in sample_ids:
        payload = _request_json(base_url, f"queries/fulldata/{sample_id}", api_key.strip())
        records = payload.get("data", [])
        for record in records if isinstance(records, list) else []:
            if not isinstance(record, dict):
                continue
            row = {
                "Sample": record.get("sampleName") or str(sample_id),
                "SampleID": record.get("sampleNum", sample_id),
                "Latitude": record.get("latitude"),
                "Longitude": record.get("longitude"),
                "Tectonic_Setting": record.get("tectonicSetting"),
                "Rock_Types": "; ".join(map(str, record.get("rockTypes") or [])),
                "Rock_Classes": "; ".join(map(str, record.get("rockClasses") or [])),
                "Materials": "; ".join(map(str, record.get("materials") or [])),
                "Minerals": "; ".join(map(str, record.get("minerals") or [])),
                "Methods": "; ".join(map(str, record.get("method") or [])),
                "Location": "; ".join(map(str, record.get("locationNames") or [])),
                "References": json.dumps(record.get("references", []), ensure_ascii=False),
            }
            item_names = record.get("itemName") or []
            values = record.get("values") or []
            units = record.get("units") or []
            item_groups = record.get("itemGroup") or []
            unit_map = {}
            for idx, item in enumerate(item_names):
                if idx >= len(values):
                    continue
                name = str(item).strip()
                if not name:
                    continue
                value = pd.to_numeric(pd.Series([values[idx]]), errors="coerce").iloc[0]
                if pd.notna(value):
                    # Preserve duplicate determinations in an audit column below;
                    # the analysis value is the first returned determination.
                    row.setdefault(name, value)
                if idx < len(units):
                    unit_map[name] = units[idx]
            row["Element_Units"] = json.dumps(unit_map, ensure_ascii=False)
            if item_groups:
                row["Element_Groups"] = json.dumps(dict(zip(item_names, item_groups)), ensure_ascii=False)
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)
