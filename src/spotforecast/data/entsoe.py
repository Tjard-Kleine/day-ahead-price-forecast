"""Downloads data of the ENTSO-E Transparency Platform for phase 4 (ROADMAP.md, section "Model v4", step A2) and writes
them hourly next to the SMARD data:

- the day-ahead forecasts of load, wind and solar of the neighbouring bidding zones;
- the unavailability of power plants in Germany and France, **as it was known at 12:00 on the day before** each
  delivery day, reconstructed from the versions of the outage messages and their publication times;
- the installed generation capacity per fuel, one value per year.

Forecasts and capacities come from the API, which needs a personal security token, read from the environment variable
ENTSOE_API_KEY. Outages come from the File Library, which needs the user name and password of the ENTSO-E account in
ENTSOE_USERNAME and ENTSOE_PASSWORD. None of them is ever written to a file or a message. The data are not in the
repository: the reuse terms of the platform are not clear enough for that (data/README.md). Downloads are cached in
data/raw/entsoe/cache/, so an interrupted run continues where it stopped and a later run only fetches what is new.

    python -m spotforecast.data.entsoe --smard data/raw/smard_2026-12-20.parquet --output data/raw/entsoe_2026-12-20.parquet \
        --parts forecasts capacities
    python -m spotforecast.data.entsoe --smard data/raw/smard_2026-12-20.parquet \
        --output data/raw/entsoe-outages_2026-12-20.parquet --parts outages

Outages: the API answers a query by bidding zone and period only with the *latest* version of every message, and
asking for the earlier versions one message at a time takes 25 to 140 seconds per message (about 700 messages a month
for Germany alone have several versions). The File Library has one file per month with the time slices in that month
of every version of every message and its publication time (VersionPublicationTimestamp); the installed capacity of
the units comes from its master data. For a delivery day D the version in force is the highest one published until
12:00 on D-1; a cancelled or withdrawn version means no outage. The unavailable capacity of a unit in an hour is the
installed power minus the smallest available power of the messages in force, weighted by the share of the hour that
the outage covers (unavailable_capacity). For live forecasts the API is enough: at 12:00 on D-1 the latest version is
the one in force (list_outages).
"""
import argparse
import csv
import gzip
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from spotforecast.config import PROJECT_ROOT

API_URL = "https://web-api.tp.entsoe.eu/api"
TOKEN_VARIABLE = "ENTSOE_API_KEY"
CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "entsoe" / "cache"
SMARD = PROJECT_ROOT / "data" / "raw" / "smard.parquet"
TZ = "Europe/Berlin"

# EIC codes of the bidding zones
ZONES = {"DE": "10Y1001A1001A82H", "FR": "10YFR-RTE------C", "NL": "10YNL----------L", "BE": "10YBE----------2",
         "AT": "10YAT-APG------L", "CH": "10YCH-SWISSGRIDZ", "CZ": "10YCZ-CEPS-----N", "PL": "10YPL-AREA-----S",
         "DK1": "10YDK-1--------W"}
FORECAST_ZONES = ["FR", "NL", "BE", "AT", "CH", "CZ", "PL", "DK1"]
OUTAGE_ZONES = ["DE", "FR"]
CAPACITY_ZONES = ["DE", "FR"]

# production types of the platform, grouped by what sets the price
PSR_GROUPS = {"B01": "biomass", "B02": "lignite", "B03": "gas", "B04": "gas", "B05": "hard coal", "B06": "oil",
              "B07": "oil", "B08": "other", "B09": "other", "B10": "pumped storage", "B11": "hydro",
              "B12": "hydro", "B13": "other", "B14": "nuclear", "B15": "other", "B16": "solar", "B17": "other",
              "B18": "wind", "B19": "wind", "B20": "other", "B25": "storage"}
GROUPS = ["nuclear", "lignite", "hard coal", "gas", "oil", "biomass", "hydro", "pumped storage", "storage", "other",
          "wind", "solar"]
# the plants that can be dispatched to cover the residual load; without "storage" (B25), which Germany reports only
# from 2025 on (11 GW at once, mostly batteries), so that the sum has no break
DISPATCHABLE = ["nuclear", "lignite", "hard coal", "gas", "oil", "biomass", "hydro", "pumped storage", "other"]
# a column with more missing hours than this share is not written (e.g. the Czech wind forecast, which starts in
# December 2026)
MAX_MISSING = 0.5
INACTIVE = {"A09", "A13"}  # cancelled, withdrawn

MAX_DOCUMENTS = 200  # per answer of the outage query
MAX_OFFSET = 4800
FINAL_AFTER = pd.Timedelta(days=7)  # a cached chunk counts as final when it was fetched this long after its end


class EntsoeError(RuntimeError):
    pass


class Client:
    """Requests to the API with the token of the environment, at most max_per_minute requests (the platform allows
    about 400), retries after server errors and timeouts. get() returns None when the platform has no data."""

    def __init__(self, max_per_minute: int=300, retries: int=6, timeout: float=600):
        self.token = os.environ.get(TOKEN_VARIABLE, "")
        if not self.token:
            raise EntsoeError(f"The environment variable {TOKEN_VARIABLE} is not set (ROADMAP.md, section "
                              f"\"Model v4\", where the user steps in).")
        self.interval = 60.0 / max_per_minute
        self.retries, self.timeout = retries, timeout
        self.lock = threading.Lock()
        self.next_slot = 0.0
        self.requests = 0

    def _wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + self.interval
            self.requests += 1
        time.sleep(max(0.0, slot - now))

    def get(self, params: dict) -> Optional[bytes]:
        url = API_URL + "?" + urllib.parse.urlencode({"securityToken": self.token, **params})
        for attempt in range(self.retries):
            self._wait()
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as response:
                    body = response.read()
                return None if no_data(body) else body
            except urllib.error.HTTPError as error:
                body = error.read()
                if no_data(body):
                    return None
                if error.code == 400:
                    raise EntsoeError(f"HTTP 400 for {describe(params)}: {reason(body)}") from None
                wait, problem = (60 if error.code == 429 else 2 ** attempt * 5), f"HTTP {error.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
                # only the kind of the error: its text could contain the address with the token
                wait, problem = 2 ** attempt * 5, type(error).__name__
            if attempt < self.retries - 1:
                print(f"  {problem}, attempt {attempt + 1} of {self.retries}, again in {wait} s: {describe(params)}",
                      flush=True)
                time.sleep(wait)
        raise EntsoeError(f"No answer after {self.retries} attempts for {describe(params)}")


def describe(params: dict) -> str:
    return ", ".join(f"{key}={value}" for key, value in params.items() if key != "securityToken")


def reason(body: bytes) -> str:
    match = re.search(rb"<text>(.*?)</text>", body, re.S)
    return match.group(1).decode(errors="replace") if match else body[:200].decode(errors="replace")


def no_data(body: bytes) -> bool:
    """The platform answers an empty query with an acknowledgement of reason code 999."""
    return b"Acknowledgement_MarketDocument" in body[:400] and b"<code>999</code>" in body


# ---------------------------------------------------------------------------------------------------------- parsing

def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def child(element: ET.Element, name: str) -> Optional[ET.Element]:
    for _c in element:
        if local(_c.tag) == name:
            return _c
    return None


def children(element: ET.Element, name: str) -> list[ET.Element]:
    return [_c for _c in element if local(_c.tag) == name]


def text(element: ET.Element, name: str, default: Optional[str]=None) -> Optional[str]:
    found = child(element, name)
    return found.text.strip() if found is not None and found.text else default


def utc(value: str) -> pd.Timestamp:
    return pd.Timestamp(value).tz_convert("UTC") if pd.Timestamp(value).tzinfo else pd.Timestamp(value, tz="UTC")


def duration(value: str) -> pd.DateOffset | pd.Timedelta:
    """ISO 8601 durations of the platform: PT15M, PT60M, PT1M, P1D, P7D, P1M, P1Y."""
    match = re.fullmatch(r"P(?:(\d+)Y)?(?:(\d+)M)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?)?", value)
    if not match:
        raise EntsoeError(f"Unknown resolution {value}")
    years, months, days, hours, minutes = (int(_g) if _g else 0 for _g in match.groups())
    if years or months:
        return pd.DateOffset(years=years, months=months)
    return pd.Timedelta(days=days, hours=hours, minutes=minutes)


def blocks(period: ET.Element, curve_type: str) -> list[tuple[pd.Timestamp, pd.Timestamp, float]]:
    """The (start, end, quantity) blocks of a period. Curve type A01: every position is one resolution step; A03
    (variable sized blocks): a value holds until the next position, the last one until the end of the period."""
    interval = child(period, "timeInterval")
    start, end = utc(text(interval, "start")), utc(text(interval, "end"))
    step = duration(text(period, "resolution"))
    points = sorted((int(text(_p, "position")), float(text(_p, "quantity"))) for _p in children(period, "Point"))
    result = []
    for i, (position, quantity) in enumerate(points):
        block_start = start + (position - 1) * step
        if curve_type == "A03":
            block_end = start + (points[i + 1][0] - 1) * step if i + 1 < len(points) else end
        else:
            block_end = block_start + step
        result.append((block_start, min(block_end, end), quantity))
    return result


def parse_timeseries(xml: bytes) -> list[tuple[dict, pd.Series]]:
    """The time series of a publication document (forecasts, capacities): their attributes (psrType, businessType)
    and the values at the start of every block, hourly means for finer resolutions."""
    root = ET.fromstring(xml)
    result = []
    for series in children(root, "TimeSeries"):
        attributes = {"businessType": text(series, "businessType")}
        psr = child(series, "MktPSRType")
        if psr is not None:
            attributes["psrType"] = text(psr, "psrType")
        curve_type = text(series, "curveType", "A01")
        parts = []
        for period in children(series, "Period"):
            step = duration(text(period, "resolution"))
            if isinstance(step, pd.DateOffset):  # yearly capacities: one value per block start
                parts.append(pd.Series({_s: _q for _s, _e, _q in blocks(period, curve_type)}, dtype=float))
                continue
            interval = child(period, "timeInterval")
            grid = pd.date_range(utc(text(interval, "start")), utc(text(interval, "end")), freq=step,
                                 inclusive="left")
            points = sorted((int(text(_p, "position")), float(text(_p, "quantity")))
                            for _p in children(period, "Point"))
            filled = np.full(len(grid), np.nan)
            for i, (position, quantity) in enumerate(points):
                if curve_type == "A03":  # holds until the next position
                    filled[position - 1:points[i + 1][0] - 1 if i + 1 < len(points) else len(grid)] = quantity
                else:
                    filled[position - 1] = quantity
            filled = pd.Series(filled, index=grid)
            parts.append(filled.resample("h").mean() if step < pd.Timedelta(hours=1) else filled)
        if parts:
            values = pd.concat(parts)
            result.append((attributes, values[~values.index.duplicated(keep="last")].sort_index()))
    return result


def parse_outage(xml: bytes) -> dict:
    """One version of an outage message: mRID, revision, publication time, status and per unit the nominal power and
    the available power during the outage, as (start, end, MW) with times in seconds since 1970 (UTC)."""
    root = ET.fromstring(xml)
    status = child(root, "docStatus")
    version = {"mrid": text(root, "mRID"), "revision": int(text(root, "revisionNumber")),
               "created": int(utc(text(root, "createdDateTime")).timestamp()),
               "status": text(status, "value", "") if status is not None else "", "units": []}
    for series in children(root, "TimeSeries"):
        fields = {local(_c.tag): _c for _c in series}
        nominal = fields.get("production_RegisteredResource.pSRType.powerSystemResources.nominalP")
        unit = {"business_type": text(series, "businessType"),
                "psr": text(series, "production_RegisteredResource.pSRType.psrType"),
                "unit": text(series, "production_RegisteredResource.pSRType.powerSystemResources.mRID")
                        or text(series, "production_RegisteredResource.mRID"),
                "name": text(series, "production_RegisteredResource.pSRType.powerSystemResources.name")
                        or text(series, "production_RegisteredResource.name"),
                "nominal": float(nominal.text) if nominal is not None and nominal.text else None,
                "periods": []}
        for period in children(series, "Available_Period"):
            for start, end, quantity in blocks(period, text(series, "curveType", "A03")):
                unit["periods"].append([int(start.timestamp()), int(end.timestamp()), quantity])
        version["units"].append(unit)
    return version


def outage_documents(body: Optional[bytes]) -> list[dict]:
    """The versions in an answer of the outage query: a ZIP file with one XML file per message."""
    if body is None:
        return []
    if not body.startswith(b"PK"):
        return [parse_outage(body)]
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        return [parse_outage(archive.read(_n)) for _n in archive.namelist()]


# ------------------------------------------------------------------------------------------------------------ cache

def cache_path(*parts: str, suffix: str=".json.gz") -> Path:
    name = "_".join(re.sub(r"[^A-Za-z0-9.-]", "-", str(_p)) for _p in parts) + suffix
    return CACHE_DIR / name


def is_final(path: Path, chunk_end: pd.Timestamp) -> bool:
    """A cached chunk can be reused when it was fetched at least FINAL_AFTER after its end."""
    return path.exists() and pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC") >= chunk_end + FINAL_AFTER


def read_json(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    temporary.replace(path)


def stamp(ts: pd.Timestamp) -> str:
    return ts.tz_convert("UTC").strftime("%Y%m%d%H%M")


def chunks(start: pd.Timestamp, end: pd.Timestamp, freq: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Consecutive (start, end) windows that cover start to end, cut at the boundaries of freq ("YS", "MS")."""
    cuts = [start] + [_c for _c in pd.date_range(start, end, freq=freq, tz="UTC") if start < _c < end] + [end]
    return list(zip(cuts[:-1], cuts[1:]))


# -------------------------------------------------------------------------------------------------------- forecasts

def fetch_series(client: Client, kind: str, zone: str, start: pd.Timestamp, end: pd.Timestamp) -> list:
    """The time series of one document kind for one zone and window, cached as hourly values."""
    path = cache_path(kind, zone, stamp(start), stamp(end))
    if is_final(path, end):
        return [(_a, pd.Series(_v, index=pd.to_datetime(_i, unit="s", utc=True), dtype=float))
                for _a, _i, _v in read_json(path)]
    params = {"periodStart": stamp(start), "periodEnd": stamp(end)}
    if kind == "load":
        params.update(documentType="A65", processType="A01", outBiddingZone_Domain=ZONES[zone])
    elif kind == "wind_solar":
        params.update(documentType="A69", processType="A01", in_Domain=ZONES[zone])
    elif kind == "capacity":
        params.update(documentType="A68", processType="A33", in_Domain=ZONES[zone])
    began = time.monotonic()
    body = client.get(params)
    series = parse_timeseries(body) if body is not None else []
    write_json(path, [(_a, [int(_t.timestamp()) for _t in _s.index], _s.tolist()) for _a, _s in series])
    print(f"{kind} {zone} {start:%Y-%m-%d} to {end:%Y-%m-%d}: {len(series)} series, "
          f"{time.monotonic() - began:.0f} s", flush=True)
    return series


def download_forecasts(client: Client, start: pd.Timestamp, end: pd.Timestamp, workers: int=4) -> pd.DataFrame:
    """Hourly day-ahead forecasts of the FORECAST_ZONES: "<zone> forecast load", "... wind", "... solar" (MW)."""
    jobs = [(_k, _z, _s, _e) for _z in FORECAST_ZONES for _k in ["load", "wind_solar"]
            for _s, _e in chunks(start, end, "YS")]
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda job: (job, fetch_series(client, *job)), jobs))
    pieces = []
    for (kind, zone, _, _), series in results:
        for attributes, values in series:
            if kind == "load":
                pieces.append((f"{zone} forecast load", "load", values))
            elif PSR_GROUPS.get(attributes.get("psrType")) in ("wind", "solar"):
                group = PSR_GROUPS[attributes["psrType"]]
                pieces.append((f"{zone} forecast {group}", attributes["psrType"], values))
    frame = combine(pieces)
    print(f"forecasts: {frame.shape[1]} columns from {len(jobs)} requests", flush=True)
    return frame


def combine(pieces: list[tuple[str, str, pd.Series]]) -> pd.DataFrame:
    """Columns from pieces (column, production type, values): the pieces of one production type are joined (a time
    that two requests both return counts once), then the production types of a column are added up (wind is onshore
    plus offshore)."""
    by_type = {}
    for column, psr, values in pieces:
        by_type.setdefault((column, psr), []).append(values)
    columns = {}
    for (column, psr), parts in by_type.items():
        joined = pd.concat(parts)
        columns.setdefault(column, []).append(joined[~joined.index.duplicated(keep="last")].sort_index())
    return pd.DataFrame({_c: pd.concat(_p, axis=1).sum(axis=1, min_count=1) for _c, _p in columns.items()}).sort_index()


def download_capacities(client: Client, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """The installed capacity per group and zone (MW), one value per year that holds until the next one. A
    production type that a zone does not report in a year has no capacity in that year (German nuclear from 2024)."""
    pieces = []
    for zone in CAPACITY_ZONES:
        for chunk_start, chunk_end in chunks(start - pd.DateOffset(years=1), end, "YS"):
            for attributes, values in fetch_series(client, "capacity", zone, chunk_start, chunk_end):
                group = PSR_GROUPS.get(attributes.get("psrType"))
                if group is not None:
                    pieces.append((f"{zone} installed {group}", attributes["psrType"], values))
    frame = combine([(_c, _p, _v.fillna(0.0)) for _c, _p, _v in pieces])
    for zone in CAPACITY_ZONES:
        reported = frame.filter(like=f"{zone} installed ").notna().any(axis=1)
        zone_columns = [_c for _c in frame if _c.startswith(f"{zone} installed ")]
        frame.loc[reported, zone_columns] = frame.loc[reported, zone_columns].fillna(0.0)
    for zone in CAPACITY_ZONES:
        dispatchable = [f"{zone} installed {_g}" for _g in DISPATCHABLE if f"{zone} installed {_g}" in frame]
        frame[f"{zone} installed dispatchable"] = frame[dispatchable].sum(axis=1, min_count=1)
    print(f"capacities: {frame.shape[1]} columns", flush=True)
    return frame


# ---------------------------------------------------------------------------------------------------------- outages

def list_outages(client: Client, zone: str, start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    """The latest version of every outage message of a zone whose outage overlaps the window, page by page; a
    window with more than MAX_OFFSET + MAX_DOCUMENTS messages is split."""
    path = cache_path("outages", zone, stamp(start), stamp(end))
    if is_final(path, end):
        return read_json(path)
    documents = []
    for offset in range(0, MAX_OFFSET + 1, MAX_DOCUMENTS):
        body = client.get({"documentType": "A80", "biddingZone_Domain": ZONES[zone], "periodStart": stamp(start),
                           "periodEnd": stamp(end), "offset": offset})
        page = outage_documents(body)
        documents += page
        if len(page) < MAX_DOCUMENTS:
            break
    else:
        middle = start + (end - start) / 2
        documents = list_outages(client, zone, start, middle.floor("h")) + \
                    list_outages(client, zone, middle.floor("h"), end)
    write_json(path, documents)
    return documents


# The File Library (the successor of the SFTP service) has one file per month with every version of every outage
# message that has a time slice in that month, each version with its publication time. It needs the user name and
# password of the ENTSO-E account, not the token. Format checked on the file of November 2024 (2026-12-21).
FMS_URL = "https://fms.tp.entsoe.eu"
KEYCLOAK_URL = "https://keycloak.tp.entsoe.eu/realms/tp/protocol/openid-connect/token"
USER_VARIABLE, PASSWORD_VARIABLE = "ENTSOE_USERNAME", "ENTSOE_PASSWORD"
# generation units (15.1.A, B) and production units (15.1.C, D) in one file per month
OUTAGE_FOLDER = "UnavailabilityOfProductionAndGenerationUnits_15.1.A_B_C_D_r3.1"
# the master data of the units with their installed capacity and its validity
UNITS_FOLDER = "ProductionAndGenerationUnits_r3.1"
# production types as the files name them
PRODUCTION_TYPES = {"Biomass": "B01", "Fossil Brown coal/Lignite": "B02", "Fossil Coal-derived gas": "B03",
                    "Fossil Gas": "B04", "Fossil Hard coal": "B05", "Fossil Oil": "B06", "Fossil Oil shale": "B07",
                    "Fossil Peat": "B08", "Geothermal": "B09", "Hydro Pumped Storage": "B10",
                    "Hydro Run-of-river and poundage": "B11", "Hydro Water Reservoir": "B12", "Marine": "B13",
                    "Nuclear": "B14", "Other renewable": "B15", "Solar": "B16", "Waste": "B17",
                    "Wind Offshore": "B18", "Wind Onshore": "B19", "Other": "B20", "Energy storage": "B25"}
STATUS_CODES = {"Active": "", "Cancelled": "A09", "Withdrawn": "A13"}
# the areas of a bidding zone in the files: a German unit is listed for the bidding zone or for one of the four
# control areas (never both, checked); before October 2018 the bidding zone was Germany-Austria-Luxembourg, whose
# rows count only for the German units
AREAS = {"DE": {"DE_LU", "DE_50HzT", "DE_Amprion", "DE_TenneT_GER", "DE_TransnetBW"}, "FR": {"FR"}}
OLD_AREAS = {"DE": {"DE_AT_LU"}, "FR": set()}
OUTAGE_COLUMNS = {"InstanceCode": "mrid", "Version": "version", "Status": "status",
                  "VersionPublicationTimestamp(UTC)": "published", "StartTimeSeries(UTC)": "start",
                  "EndTimeSeries(UTC)": "end", "AvailableCapacity[MW]": "available",
                  "ProductionType": "production_type", "AssetCode": "asset", "AssetType": "level",
                  "AreaMapCode": "area"}
ROW_COLUMNS = ["zone", "mrid", "version", "status", "published", "start", "end", "available", "nominal",
               "production_type", "asset", "level"]


class FileLibrary:
    """Lists and downloads files of the File Library with a token of the account, renewed before it expires."""

    def __init__(self, timeout: float=600):
        self.user = os.environ.get(USER_VARIABLE, "")
        self.password = os.environ.get(PASSWORD_VARIABLE, "")
        if not self.user or not self.password:
            raise EntsoeError(f"The File Library needs the environment variables {USER_VARIABLE} and "
                              f"{PASSWORD_VARIABLE} (ROADMAP.md, section \"Model v4\", where the user steps in).")
        self.timeout = timeout
        self.token, self.expires = "", 0.0

    def _authorization(self) -> dict:
        if time.monotonic() > self.expires - 30:
            form = urllib.parse.urlencode({"client_id": "tp-fms-public", "grant_type": "password",
                                           "username": self.user, "password": self.password}).encode()
            try:
                with urllib.request.urlopen(urllib.request.Request(KEYCLOAK_URL, data=form), timeout=60) as answer:
                    token = json.load(answer)
            except urllib.error.HTTPError as error:
                raise EntsoeError(f"The login at the File Library failed (HTTP {error.code}); check "
                                  f"{USER_VARIABLE} and {PASSWORD_VARIABLE}") from None
            self.token, self.expires = token["access_token"], time.monotonic() + float(token.get("expires_in", 300))
        return {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}

    def _post(self, endpoint: str, body: dict) -> bytes:
        for attempt in range(5):
            request = urllib.request.Request(f"{FMS_URL}/{endpoint}", data=json.dumps(body).encode(),
                                             headers=self._authorization())
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as answer:
                    return answer.read()
            except urllib.error.HTTPError as error:
                if error.code == 401:
                    self.expires = 0.0
                elif error.code < 500 and error.code != 429:
                    raise EntsoeError(f"HTTP {error.code} from the File Library ({endpoint}): "
                                      f"{error.read()[:300].decode(errors='replace')}") from None
                problem = f"HTTP {error.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
                problem = type(error).__name__
            print(f"  File Library: {problem}, attempt {attempt + 1} of 5 ({endpoint})", flush=True)
            time.sleep(2 ** attempt * 5)
        raise EntsoeError(f"No answer from the File Library ({endpoint})")

    def files(self, folder: str) -> dict[str, str]:
        answer = json.loads(self._post("listFolder", {
            "path": f"/TP_export/{folder}/", "sorterList": [{"key": "name", "ascending": True}],
            "pageInfo": {"pageIndex": 0, "pageSize": 5000}}))
        return {_i["name"]: _i["fileId"] for _i in answer["contentItemList"]}

    def download(self, folder: str, name: str) -> bytes:
        body = self._post("downloadFileContent", {"folder": f"/TP_export/{folder}/", "filename": name,
                                                  "downloadAsZip": True, "topLevelFolder": "TP_export"})
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            return archive.read(archive.namelist()[0])


def utc_times(values: pd.Series) -> pd.Series:
    """Times of the files: UTC without a zone, with and without fractions of a second."""
    return pd.to_datetime(values, format="ISO8601", utc=True)


def read_units(content: bytes) -> pd.DataFrame:
    """The installed capacity of every generation unit and production unit with the period of its validity: columns
    asset, level ("GENERATION" or "PRODUCTION"), plant (the production unit), area, valid_from, capacity."""
    frame = pd.read_csv(io.BytesIO(content), sep="\t", encoding="utf-8-sig", low_memory=False)
    common = {"ValidityPeriodStart(UTC)": "valid_from", "AreaMapCode": "area", "ProductionUnitCode": "plant"}
    generation = frame.rename(columns={**common, "GenerationUnitCode": "asset",
                                       "GenerationUnitInstalledCapacity[MW]": "capacity"})
    production = frame.rename(columns={**common, "ProductionUnitInstalledCapacity[MW]": "capacity"})
    production["asset"] = production["plant"]
    columns = ["asset", "plant", "area", "valid_from", "capacity"]
    units = pd.concat([generation[columns].assign(level="GENERATION"),
                       production[columns].drop_duplicates().assign(level="PRODUCTION")], ignore_index=True)
    units = units.dropna(subset=["asset"])
    units["valid_from"] = utc_times(units["valid_from"])
    return units


def nominal_capacity(rows: pd.DataFrame, units: pd.DataFrame) -> pd.Series:
    """The installed capacity of the unit of every row, valid at the start of the row; else the last known one."""
    known = units.dropna(subset=["capacity"]).sort_values("valid_from")
    ordered = rows[["asset", "level", "start"]].reset_index().sort_values("start")
    matched = pd.merge_asof(ordered, known[["asset", "level", "valid_from", "capacity"]], left_on="start",
                            right_on="valid_from", by=["asset", "level"], direction="backward")
    nominal = matched.set_index("index")["capacity"].reindex(rows.index)
    latest = known.groupby(["asset", "level"])["capacity"].last()
    fallback = pd.Series(list(zip(rows["asset"], rows["level"])), index=rows.index).map(latest)
    return nominal.fillna(fallback)


def read_outage_file(content: bytes, units: pd.DataFrame, zones: list[str]) -> pd.DataFrame:
    """The rows of a monthly outage file that belong to the bidding zones, one row per time slice of one unit in one
    version, with the installed capacity of the unit; times in UTC. A production unit whose generation units have
    messages of their own in the file is left out, so that no outage counts twice."""
    # the files do not quote: a comment may be a single quotation mark (July 2021)
    frame = pd.read_csv(io.BytesIO(content), sep="\t", encoding="utf-8-sig", quoting=csv.QUOTE_NONE, low_memory=False)
    missing = [_c for _c in OUTAGE_COLUMNS if _c not in frame]
    if missing:
        raise EntsoeError(f"The outage file has no column {missing}; it has {list(frame.columns)}")
    frame = frame[list(OUTAGE_COLUMNS)].rename(columns=OUTAGE_COLUMNS)
    selected = []
    for zone in zones:
        own_units = set(units.loc[units["area"].isin(AREAS[zone]), "asset"])
        in_zone = frame["area"].isin(AREAS[zone]) | (frame["area"].isin(OLD_AREAS[zone])
                                                     & frame["asset"].isin(own_units))
        selected.append(frame[in_zone].assign(zone=zone))
    frame = pd.concat(selected, ignore_index=True)
    generation = set(frame.loc[frame["level"] == "GENERATION", "asset"])
    plants_with_units = set(units.loc[(units["level"] == "GENERATION") & units["asset"].isin(generation), "plant"])
    frame = frame[(frame["level"] == "GENERATION")
                  | ((frame["level"] == "PRODUCTION") & ~frame["asset"].isin(plants_with_units))].copy()
    for column in ["published", "start", "end"]:
        frame[column] = utc_times(frame[column])
    frame["nominal"] = nominal_capacity(frame, units)
    return frame[ROW_COLUMNS].drop_duplicates()


def download_units(library: FileLibrary) -> pd.DataFrame:
    """The master data of the units, fetched again when the cached copy is older than FINAL_AFTER."""
    path = cache_path("fms-units", suffix=".parquet")
    if not path.exists() or pd.Timestamp.now(tz="UTC") - pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC") \
            > FINAL_AFTER:
        name = next(iter(library.files(UNITS_FOLDER)))
        path.parent.mkdir(parents=True, exist_ok=True)
        read_units(library.download(UNITS_FOLDER, name)).to_parquet(path)
    return pd.read_parquet(path)


def download_outage_files(library: FileLibrary, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """The rows of the OUTAGE_ZONES in the monthly outage files from the month of first to three months after the
    month of last (so that a later version that moves an outage away from the data is seen), each month cached as a
    small parquet file (the files themselves cover all of Europe, up to 65 MB a month)."""
    names = library.files(OUTAGE_FOLDER)
    units = download_units(library)
    month = lambda moment: moment.tz_convert(TZ).tz_localize(None).to_period("M")
    months = pd.period_range(month(first), month(last) + 3, freq="M")
    parts = []
    for month in months:
        path = cache_path("fms-outages", f"{month.year}-{month.month:02d}", suffix=".parquet")
        month_end = (month + 1).start_time.tz_localize("UTC")
        if is_final(path, month_end):
            parts.append(pd.read_parquet(path))
            continue
        name = next((_n for _n in names if _n.startswith(f"{month.year}_{month.month:02d}_")), None)
        if name is None:
            print(f"outage file {month} is missing in the File Library", flush=True)
            continue
        began = time.monotonic()
        rows = read_outage_file(library.download(OUTAGE_FOLDER, name), units, OUTAGE_ZONES)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows.to_parquet(path)
        parts.append(rows)
        counts = rows.groupby("zone")["mrid"].nunique().to_dict()
        print(f"outage file {month}: messages {counts}, {int(rows['nominal'].isna().sum())} rows without installed "
              f"capacity, {time.monotonic() - began:.0f} s", flush=True)
    return pd.concat(parts, ignore_index=True).drop_duplicates() if parts else pd.DataFrame(columns=ROW_COLUMNS)


def versions_from_rows(rows: pd.DataFrame) -> dict[str, list]:
    """The versions of every message from the rows of the outage files, in the form of parse_outage. A version
    collects its time slices from all monthly files; units without a known installed capacity are left out."""
    rows = rows.dropna(subset=["nominal"]).sort_values(["mrid", "version", "asset", "start"], kind="stable")
    seconds = lambda column: ((rows[column] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    columns = [rows["mrid"].to_numpy(), rows["version"].to_numpy(), seconds("published"), rows["status"].to_numpy(),
               rows["asset"].to_numpy(), rows["production_type"].to_numpy(), rows["nominal"].to_numpy(),
               seconds("start"), seconds("end"), rows["available"].to_numpy()]
    versions, current, units = {}, None, None
    for mrid, version, created, status, asset, production_type, nominal, start, end, available in zip(*columns):
        if current is None or current["mrid"] != mrid or current["revision"] != int(version):
            units = {}
            current = {"mrid": mrid, "revision": int(version), "created": int(created),
                       "status": STATUS_CODES.get(status, status), "units": []}
            versions.setdefault(mrid, []).append(current)
        current["created"] = max(current["created"], int(created))
        unit = units.get(asset)
        if unit is None:
            unit = units[asset] = {"psr": PRODUCTION_TYPES.get(production_type), "unit": asset,
                                   "nominal": float(nominal), "periods": []}
            current["units"].append(unit)
        unit["periods"].append([int(start), int(end), float(available)])
    return versions


def unavailable_capacity(versions: dict[str, list], hours: pd.DatetimeIndex, cutoff_hour: int=12) -> pd.DataFrame:
    """The unavailable capacity per group (MW) in every hour of a delivery day D as it was known at cutoff_hour on
    D-1 (local time). hours are the consecutive hour starts in UTC.

    The version of a message in force at a cutoff is the highest one published until then (the publication times of
    two versions are sometimes in the wrong order, by seconds). A message gives the capacity that remains available
    of a unit; when several messages about one unit are in force at once (a copy of the message for the bidding zone
    and for the control area, or a new message instead of a new version), the smallest availability counts:

        unavailable of a unit in hour h = max over its messages of (installed - available) * share of h covered
    """
    hours = pd.DatetimeIndex(hours).tz_convert("UTC")
    seconds = (hours.asi8 // 10**9).astype(np.int64)
    if len(seconds) > 1 and not (np.diff(seconds) == 3600).all():
        raise EntsoeError("The hours have to be consecutive")
    days = hours.tz_convert(TZ).normalize()
    day_starts, first_hour = np.unique(days.asi8, return_index=True)
    # 12:00 on D-1 in local time, also on the days of the clock change
    local_days = pd.DatetimeIndex(day_starts, tz="UTC").tz_convert(TZ).tz_localize(None)
    cutoffs = (local_days - pd.Timedelta(days=1) + pd.Timedelta(hours=cutoff_hour)).tz_localize(TZ)
    cutoffs = (cutoffs.tz_convert("UTC").asi8 // 10**9).astype(np.int64)
    first_hour = np.append(first_hour, len(hours))
    origin, never = seconds[0], np.iinfo(np.int64).max

    # the periods of every unit, each cut to the delivery hours of the days whose cutoff its version is in force at
    periods = {}
    for message in versions.values():
        ordered = sorted(message, key=lambda _v: _v["revision"])
        later = never  # the first publication of a higher version
        valid_until = []
        for version in reversed(ordered):
            valid_until.append(later)
            later = min(later, version["created"])
        for version, until in zip(ordered, reversed(valid_until)):
            if version["status"] in INACTIVE or until <= version["created"]:
                continue
            d0, d1 = np.searchsorted(cutoffs, version["created"]), np.searchsorted(cutoffs, until)
            if d0 >= d1:
                continue
            window_start, window_end = origin + 3600 * first_hour[d0], origin + 3600 * first_hour[d1]
            for unit in version["units"]:
                group = PSR_GROUPS.get(unit["psr"])
                if group is None or unit["nominal"] is None:
                    continue
                for start, end, available in unit["periods"]:
                    start, end = max(start, window_start), min(end, window_end)
                    if unit["nominal"] > available and end > start:
                        periods.setdefault((unit["unit"], group), []).append((start, end, unit["nominal"] - available))

    totals = {_g: np.zeros(len(hours)) for _g in GROUPS}
    for (_, group), unit_periods in periods.items():
        unit = np.zeros(len(hours))
        for start, end, missing in unit_periods:
            i0, i1 = (start - origin) // 3600, -(-(end - origin) // 3600)
            hour_starts = origin + 3600 * np.arange(i0, i1)
            share = (np.minimum(end, hour_starts + 3600) - np.maximum(start, hour_starts)) / 3600
            np.maximum(unit[i0:i1], missing * share, out=unit[i0:i1])
        totals[group] += unit
    frame = pd.DataFrame(totals, index=hours)
    frame["dispatchable"] = frame[DISPATCHABLE].sum(axis=1)
    return frame


# ------------------------------------------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description="Downloads ENTSO-E data and writes them hourly next to the SMARD "
                                                 "data.")
    parser.add_argument("--smard", default=str(SMARD), help="the SMARD file whose hours are filled")
    parser.add_argument("--output", required=True, help="e.g. data/raw/entsoe_2026-12-20.parquet")
    parser.add_argument("--parts", nargs="+", default=["forecasts", "capacities", "outages"])
    parser.add_argument("--start", help="first day, default: the first day of the SMARD file")
    parser.add_argument("--end", help="last day, default: the last day of the SMARD file")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    dates = pd.read_parquet(args.smard, columns=["Date"])["Date"]
    dates = dates.dt.tz_convert(TZ) if dates.dt.tz is not None else dates.dt.tz_localize(TZ)
    first = pd.Timestamp(args.start, tz=TZ) if args.start else dates.min()
    last = pd.Timestamp(args.end, tz=TZ) + pd.Timedelta(hours=23) if args.end else dates.max()
    dates = dates[(dates >= first) & (dates <= last)]
    start, end = dates.min().tz_convert("UTC"), dates.max().tz_convert("UTC") + pd.Timedelta(hours=1)
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    client = Client()
    print(f"ENTSO-E data for {first:%Y-%m-%d} to {last:%Y-%m-%d %H:%M}, parts: {', '.join(args.parts)}", flush=True)

    frames = []
    if "forecasts" in args.parts:
        frames.append(download_forecasts(client, start - pd.Timedelta(days=1), end, args.workers))
    if "capacities" in args.parts:
        frames.append(download_capacities(client, start, end))
    if "outages" in args.parts:
        # a monthly file holds the time slices of that month of every version of every message, also of versions
        # published long before; so the files from the first month on suffice
        rows = download_outage_files(FileLibrary(), start, end)
        for zone in OUTAGE_ZONES:
            unavailable = unavailable_capacity(versions_from_rows(rows[rows["zone"] == zone]), hours)
            frames.append(unavailable.add_prefix(f"{zone} unavailable "))
    table = pd.concat(frames, axis=1).sort_index()
    table = table[~table.index.duplicated(keep="last")]
    table = table.reindex(table.index.union(hours)).sort_index()
    capacity_columns = [_c for _c in table if " installed " in _c]
    table[capacity_columns] = table[capacity_columns].ffill()
    table = table.reindex(hours)
    table.index = table.index.tz_convert(TZ)
    table.index.name = "Date"
    table = table.reindex(dates.to_numpy())  # the hours of the SMARD file, in its order
    table.index.name = "Date"
    empty = table.columns[table.isna().mean() > MAX_MISSING]
    if len(empty):
        print(f"not written, more than {MAX_MISSING:.0%} of the hours missing: {', '.join(empty)}", flush=True)
        table = table.drop(columns=empty)
    table.reset_index().to_parquet(args.output)
    print(f"\n{len(table)} hours and {table.shape[1]} columns written to {args.output} "
          f"({client.requests} requests)", flush=True)
    missing = table.isna().sum()
    print("missing hours per column:")
    print(missing[missing > 0].to_string() if missing.any() else "none")


if __name__ == "__main__":
    main()
