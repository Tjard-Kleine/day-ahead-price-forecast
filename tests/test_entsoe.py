"""Tests of the ENTSO-E module: parsing, and above all that an outage only counts for a delivery day D as it was
published until 12:00 on D-1."""
import numpy as np
import pandas as pd
import pytest

from spotforecast.data.entsoe import (Client, EntsoeError, combine, no_data, parse_outage, parse_timeseries,
                                      read_outage_file, read_units, unavailable_capacity, versions_from_rows)

NS = 'xmlns="urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0"'


def test_variable_blocks_of_quarter_hours_become_hourly_means():
    xml = f"""<GL_MarketDocument {NS}><TimeSeries><businessType>A94</businessType>
        <MktPSRType><psrType>B16</psrType></MktPSRType><curveType>A03</curveType>
        <Period><timeInterval><start>2024-11-04T23:00Z</start><end>2024-11-05T01:00Z</end></timeInterval>
        <resolution>PT15M</resolution>
        <Point><position>1</position><quantity>0</quantity></Point>
        <Point><position>3</position><quantity>40</quantity></Point>
        <Point><position>5</position><quantity>100</quantity></Point>
        </Period></TimeSeries></GL_MarketDocument>""".encode()
    [(attributes, values)] = parse_timeseries(xml)
    assert attributes["psrType"] == "B16"
    # 0, 0, 40, 40 in the first hour; the last value holds until the end of the period
    assert values.tolist() == [20.0, 100.0]
    assert values.index[0] == pd.Timestamp("2024-11-04T23:00Z")


def test_an_outage_message_is_parsed_with_its_available_capacity():
    xml = """<Unavailability_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:outagedocument:3:0">
        <mRID>abc</mRID><revisionNumber>2</revisionNumber><createdDateTime>2024-11-12T07:19:30Z</createdDateTime>
        <docStatus><value>A09</value></docStatus>
        <TimeSeries><businessType>A53</businessType><curveType>A03</curveType>
        <production_RegisteredResource.mRID>P1</production_RegisteredResource.mRID>
        <production_RegisteredResource.pSRType.psrType>B04</production_RegisteredResource.pSRType.psrType>
        <production_RegisteredResource.pSRType.powerSystemResources.mRID>U1</production_RegisteredResource.pSRType.powerSystemResources.mRID>
        <production_RegisteredResource.pSRType.powerSystemResources.nominalP unit="MAW">160.0</production_RegisteredResource.pSRType.powerSystemResources.nominalP>
        <Available_Period><timeInterval><start>2024-11-01T00:00Z</start><end>2024-11-01T02:00Z</end></timeInterval>
        <resolution>PT1M</resolution>
        <Point><position>1</position><quantity>0</quantity></Point>
        <Point><position>61</position><quantity>60</quantity></Point>
        </Available_Period></TimeSeries></Unavailability_MarketDocument>""".encode()
    version = parse_outage(xml)
    assert (version["mrid"], version["revision"], version["status"]) == ("abc", 2, "A09")
    [unit] = version["units"]
    assert unit["psr"] == "B04" and unit["unit"] == "U1" and unit["nominal"] == 160.0
    start = int(pd.Timestamp("2024-11-01T00:00Z").timestamp())
    assert unit["periods"] == [[start, start + 3600, 0.0], [start + 3600, start + 7200, 60.0]]


def seconds(value: str) -> int:
    return int(pd.Timestamp(value, tz="Europe/Berlin").timestamp())


def version(revision: int, created: str, start: str, end: str, available: float=0.0, status: str="",
            mrid: str="m") -> dict:
    return {"mrid": mrid, "revision": revision, "created": seconds(created), "status": status,
            "units": [{"psr": "B14", "unit": "U1", "nominal": 100.0,
                       "periods": [[seconds(start), seconds(end), available]]}]}


HOURS = pd.date_range("2024-11-03 00:00", "2024-11-06 00:00", freq="h", inclusive="left", tz="Europe/Berlin")


def nuclear(versions: list[dict], day: str) -> np.ndarray:
    frame = unavailable_capacity({"m": versions}, HOURS.tz_convert("UTC"))
    frame.index = frame.index.tz_convert("Europe/Berlin")
    return frame.loc[day, "nuclear"].to_numpy()


def test_an_outage_counts_for_day_d_only_as_published_until_noon_on_d_minus_1():
    first = version(1, "2024-11-01 09:00", "2024-11-05 00:00", "2024-11-05 06:00")
    # published after 12:00 on 4 November: extends the outage to noon, but only known for later days
    second = version(2, "2024-11-04 13:00", "2024-11-05 00:00", "2024-11-05 12:00")
    assert nuclear([first, second], "2024-11-05").tolist() == [100.0] * 6 + [0.0] * 18
    second_in_time = version(2, "2024-11-04 11:30", "2024-11-05 00:00", "2024-11-05 12:00")
    assert nuclear([first, second_in_time], "2024-11-05").tolist() == [100.0] * 12 + [0.0] * 12


def test_a_cancelled_version_removes_the_outage_and_parts_of_hours_count_by_share():
    first = version(1, "2024-11-01 09:00", "2024-11-05 00:30", "2024-11-05 02:00", available=40.0)
    assert nuclear([first], "2024-11-05")[:3].tolist() == [30.0, 60.0, 0.0]
    cancelled = version(2, "2024-11-03 10:00", "2024-11-05 00:30", "2024-11-05 02:00", status="A09")
    assert nuclear([first, cancelled], "2024-11-05").sum() == 0.0


def test_the_highest_version_wins_also_when_its_publication_time_is_seconds_earlier():
    # as in the files of 2019: version 2 (cancelled) with a time stamp a second before version 1
    first = version(1, "2024-11-01 09:00:02", "2024-11-05 00:00", "2024-11-06 00:00")
    cancelled = version(2, "2024-11-01 09:00:01", "2024-11-05 00:00", "2024-11-06 00:00", status="A09")
    assert nuclear([first, cancelled], "2024-11-05").sum() == 0.0


def test_several_messages_about_one_unit_count_once():
    # a copy of the message (bidding zone and control area) and a second message with a partial outage
    original = version(1, "2024-11-01 09:00", "2024-11-05 00:00", "2024-11-05 12:00", mrid="a")
    copy = version(1, "2024-11-01 09:00", "2024-11-05 00:00", "2024-11-05 12:00", mrid="b")
    partial = version(1, "2024-11-01 09:00", "2024-11-05 06:00", "2024-11-06 00:00", available=40.0, mrid="c")
    frame = unavailable_capacity({"a": [original], "b": [copy], "c": [partial]}, HOURS.tz_convert("UTC"))
    frame.index = frame.index.tz_convert("Europe/Berlin")
    assert frame.loc["2024-11-05", "nuclear"].tolist() == [100.0] * 12 + [60.0] * 12


def test_a_forced_outage_published_on_the_delivery_day_is_not_known():
    forced = version(1, "2024-11-05 03:00", "2024-11-05 02:00", "2024-11-06 00:00")
    assert nuclear([forced], "2024-11-05").sum() == 0.0


def test_the_cutoff_is_noon_in_local_time_on_the_day_after_the_clock_change():
    hours = pd.date_range("2024-10-26 00:00", "2024-10-29 00:00", freq="h", inclusive="left", tz="Europe/Berlin")
    outage = version(1, "2024-10-27 11:30", "2024-10-28 00:00", "2024-10-29 00:00")
    frame = unavailable_capacity({"m": [outage]}, hours.tz_convert("UTC"))
    frame.index = frame.index.tz_convert("Europe/Berlin")
    assert frame.loc["2024-10-28", "nuclear"].eq(100.0).all()
    late = version(1, "2024-10-27 12:30", "2024-10-28 00:00", "2024-10-29 00:00")
    frame = unavailable_capacity({"m": [late]}, hours.tz_convert("UTC"))
    assert frame["nuclear"].sum() == 0.0


def test_two_requests_that_return_the_same_year_count_it_once_and_wind_adds_onshore_and_offshore():
    years = pd.to_datetime(["2023-01-01", "2024-01-01"], utc=True)
    pieces = [("DE installed lignite", "B02", pd.Series([17692.0, 18365.0], index=years)),
              ("DE installed lignite", "B02", pd.Series([18365.0], index=years[1:])),
              ("DE installed wind", "B19", pd.Series([57741.0, 60048.0], index=years)),
              ("DE installed wind", "B18", pd.Series([8000.0, 9000.0], index=years)),
              ("DE installed wind", "B19", pd.Series([60048.0], index=years[1:]))]
    frame = combine(pieces)
    assert frame["DE installed lignite"].tolist() == [17692.0, 18365.0]
    assert frame["DE installed wind"].tolist() == [65741.0, 69048.0]


UNITS_TSV = ("ValidityPeriodStart(UTC)\tValidityPeriodEnd(UTC)\tProductionUnitCode\tProductionUnitInstalledCapacity[MW]\t"
             "AreaMapCode\tGenerationUnitCode\tGenerationUnitInstalledCapacity[MW]\n"
             "2018-10-01 00:00:00\t\tP1\t200\tDE_LU\tU1\t100\n"
             "2018-10-01 00:00:00\t\tP2\t900\tFR\tU2\t900\n"
             "2018-10-01 00:00:00\t\tP4\t400\tDE_Amprion\tU4\t400\n"
             "2018-10-01 00:00:00\t\tP5\t300\tDE_LU\tU5\t150\n"
             "2018-10-01 00:00:00\t\tP5\t300\tDE_LU\tU6\t150\n"
             "2018-10-01 00:00:00\t\tP3\t500\tNL\tU3\t500\n").encode()
COLUMNS = ["InstanceCode", "Version", "OldVersion", "StartOutage(UTC)", "EndOutage(UTC)", "StartTimeSeries(UTC)",
           "EndTimeSeries(UTC)", "Status", "Type", "AreaCode", "AreaDisplayName", "AreaTypeCode", "AreaMapCode",
           "AssetCode", "AssetName", "AssetType", "ProductionType", "AvailableCapacity[MW]", "Reason", "Comment",
           "VersionPublicationTimestamp(UTC)", "UpdateTime(UTC)"]


def outage_row(mrid, version, published, start, end, available, asset, area, level="GENERATION",
               production_type="Nuclear", status="Active", comment=""):
    values = {"InstanceCode": mrid, "Version": version, "OldVersion": False, "StartOutage(UTC)": start,
              "EndOutage(UTC)": end, "StartTimeSeries(UTC)": start, "EndTimeSeries(UTC)": end, "Status": status,
              "Type": "Forced", "AreaCode": "x", "AreaDisplayName": "x", "AreaTypeCode": "BZN", "AreaMapCode": area,
              "AssetCode": asset, "AssetName": asset, "AssetType": level, "ProductionType": production_type,
              "AvailableCapacity[MW]": available, "Reason": "Failure", "Comment": comment,
              "VersionPublicationTimestamp(UTC)": published, "UpdateTime(UTC)": "2026-04-28 15:43:26.11117"}
    return "\t".join(str(values[_c]) for _c in COLUMNS)


def test_rows_of_the_file_library_become_versions_and_an_extension_counts_only_once_published():
    lines = [
        # version 1: unit out from 00:00 to 06:00 on 5 November (local time), published on 1 November
        outage_row("m1", 1, "2024-11-01 08:00:00.123", "2024-11-04 23:00:00", "2024-11-05 05:00:00", 0, "U1", "DE_LU"),
        # version 2: extended to 12:00, published at 13:00 on 4 November, too late for 5 November
        outage_row("m1", 2, "2024-11-04 12:00:00", "2024-11-04 23:00:00", "2024-11-05 11:00:00", 0, "U1", "DE_LU"),
        # a French unit, a German unit listed for its control area, a unit of another zone
        outage_row("m2", 1, "2024-11-01 08:00:00", "2024-11-04 23:00:00", "2024-11-05 23:00:00", 300, "U2", "FR"),
        outage_row("m4", 1, "2024-11-01 08:00:00", "2024-11-04 23:00:00", "2024-11-05 23:00:00", 100, "U4",
                   "DE_Amprion", production_type="Fossil Gas"),
        outage_row("m3", 1, "2024-11-01 08:00:00", "2024-11-04 23:00:00", "2024-11-05 23:00:00", 0, "U3", "NL"),
        # a plant reported as a production unit while one of its generation units has its own message: left out
        outage_row("m5", 1, "2024-11-01 08:00:00", "2024-11-04 23:00:00", "2024-11-05 23:00:00", 150, "P5", "DE_LU",
                   level="PRODUCTION", production_type="Fossil Gas"),
        outage_row("m6", 1, "2024-11-01 08:00:00", "2024-11-04 23:00:00", "2024-11-05 23:00:00", 0, "U6", "DE_LU",
                   production_type="Fossil Gas", comment='"'),  # the files do not quote
    ]
    units = read_units(UNITS_TSV)
    rows = read_outage_file(("\t".join(COLUMNS) + "\n" + "\n".join(lines) + "\n").encode(), units, ["DE", "FR"])
    assert sorted(rows["mrid"].unique()) == ["m1", "m2", "m4", "m6"]
    assert rows.set_index("mrid")["nominal"].to_dict() == {"m1": 100.0, "m2": 900.0, "m4": 400.0, "m6": 150.0}
    german = versions_from_rows(rows[rows["zone"] == "DE"])
    assert [_v["revision"] for _v in german["m1"]] == [1, 2]
    assert nuclear(german["m1"], "2024-11-05").tolist() == [100.0] * 6 + [0.0] * 18
    french = versions_from_rows(rows[rows["zone"] == "FR"])
    assert nuclear(french["m2"], "2024-11-05").tolist() == [600.0] * 24
    gas = unavailable_capacity({_m: german[_m] for _m in ["m4", "m6"]}, HOURS.tz_convert("UTC"))
    gas.index = gas.index.tz_convert("Europe/Berlin")
    assert gas.loc["2024-11-05", "gas"].eq(300.0 + 150.0).all()  # 400 - 100 of U4 and all 150 of U6, not P5


def test_an_empty_answer_is_recognised():
    body = b"""<?xml version="1.0"?><Acknowledgement_MarketDocument xmlns="x"><Reason><code>999</code>
        <text>No matching data found</text></Reason></Acknowledgement_MarketDocument>"""
    assert no_data(body)
    assert not no_data(b"PK\x03\x04")


def test_the_client_needs_the_token_from_the_environment(monkeypatch):
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    with pytest.raises(EntsoeError):
        Client()
