"""
Tests for preprocessed event data.

These tests must be run shortly after data fetching (fetch_events.py) and preprocessing (clean_events.py)
to ensure date-based assertions remain valid.

Verifies that the cleaned data meets the project requirements: geographic scope (Hauts-de-France),
time range (less than 1 year), data quality (no duplicated uid, no HTML tags, correct columns).
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
import pytest
from bs4 import BeautifulSoup

CLEANED_FILE = Path("data/processed/events_cleaned.parquet")

DEPARTMENTS = ["aisne", "nord", "oise", "pas-de-calais", "somme"]

EXPECTED_COLUMNS = [
    "title_fr",
    "description_fr",
    "longdescription_fr",
    "conditions_fr",
    "daterange_fr",
    "location_name",
    "location_address",
    "location_postalcode",
    "location_city",
    "keywords_fr",
    "canonicalurl",
    "registration",
    "uid",
    "location_department",
    "firstdate_begin",
    "lastdate_end",
    "status",
    "attendancemode",
    "latitude",
    "longitude"
]


@pytest.fixture
def df():
    """
    Load cleaned events from Parquet file.
    """

    return pd.read_parquet(CLEANED_FILE)


def test_file_exists_and_not_empty(df):
    """
    Cleaned file must exist and contain events.
    """

    assert len(df) > 0, "Cleaned file is empty"


def test_all_departments_are_valid(df):
    """
    All events must belong to a Hauts-de-France department.
    """

    invalid = df[~df["location_department"].str.lower().isin(DEPARTMENTS)]

    assert len(invalid) == 0, (
        f"Invalid departments: {invalid['location_department'].unique().tolist()}"
    )


def test_all_events_within_one_year(df):
    """
    All events must have a lastdate_begin within the past year.
    """

    one_year_ago = datetime.now(timezone.utc) - timedelta(days=366)
    dates = pd.to_datetime(df["lastdate_end"], utc=True)
    too_old = df[dates < one_year_ago]

    assert len(too_old) == 0, (
        f"{len(too_old)} events are older than one year"
    )


def test_no_duplicate_uids(df):
    """
    All uid values must be unique.
    """

    assert df["uid"].is_unique, "Duplicate uids found"


def test_no_html_tags_in_longdescription(df):
    """
    longdescription_fr must not contain HTML tags.
    """

    for desc in df["longdescription_fr"].dropna():
        if isinstance(desc, str):
            tags = BeautifulSoup(desc, "html.parser").find_all()

            assert len(tags) == 0, f"HTML found: {desc[:100]}"


def test_expected_columns_present(df):
    """
    All expected columns must be present in each event.
    """

    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    assert not missing, f"Missing columns: {missing}"


def test_status_is_plain_string(df):
    """
    status must be a plain French label, not JSON.
    """

    for status in df["status"].dropna():
        assert not status.startswith("{"), f"status is still JSON: {status}"


def test_attendancemode_is_plain_string(df):
    """
    attendancemode must be a plain French label, not JSON.
    """

    for mode in df["attendancemode"].dropna():
        assert not mode.startswith("{"), f"attendancemode is still JSON: {mode}"