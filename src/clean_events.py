"""
Clean and structure raw event data fetched from Open Agenda.

Reads the raw JSONL file, keeps only relevant columns, removes duplicated uid, removes HTML tags,
extracts French labels from JSON fields, flattens coordinates and saves the result as a Parquet file.
"""

import json
import logging
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

# Raw data file path
INPUT_FILE = Path("data/raw/events_raw.jsonl")

# Output path
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "events_cleaned.parquet"

# Logs path
LOG_DIR = Path("data/logs")

# Columns used to build the page_content for vectorization
COLUMNS_CONTENT = [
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
    "registration"
]

# Columns used as metadata for filtering
COLUMNS_METADATA = [
    "uid",
    "location_city",
    "location_department",
    "location_coordinates", # flatened into latitude and longitude during cleaning
    "firstdate_begin",
    "lastdate_end",
    "status",
    "attendancemode",
]

# All columns to keep
COLUMNS_KEEP = list(dict.fromkeys(COLUMNS_CONTENT + COLUMNS_METADATA))

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level = logging.INFO,
    format = "%(asctime)s %(levelname)s: %(message)s",
    handlers = [
        logging.StreamHandler(),
        logging.FileHandler(f"{LOG_DIR}/clean_events.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def strip_html(text):
    """
    Remove HTML tags from a string and return plain text.

    Args:
        text (str): Raw HTML string.

    Returns:
        str or None: Cleaned plain text, or None if input is null.
    """
    if pd.isna(text):
        return None

    return BeautifulSoup(text, "html.parser").get_text(separator=" ").strip()


def extract_fr_label(value):
    """
    Extract the French label from a JSON-stringified field.

    Args:
        value (str or dict): Raw field value.

    Returns:
        str or None: French label, or None if input is null.
    """
    if pd.isna(value):
        return None

    if isinstance(value, dict):
        data = value
    else:
        data = json.loads(value)

    label = data.get("label")

    if isinstance(label, dict):
        return label.get("fr")

    return label


def extract_coordinate(coords, key):
    """Extract a coordinate value from a location_coordinates dict.

    Args:
        coords (dict | None): Coordinates dict with 'lat' and 'lon' keys.
        key (str): Key to extract ('lat' or 'lon').

    Returns:
        float | None: Coordinate value, or None if input is invalid.
    """
    if isinstance(coords, dict):
        return coords.get(key)

    return None


def load_raw_data():
    """
    Load raw events from JSONL file.

    Returns:
        pd.DataFrame: Raw event data.
    """

    events = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:
            events.append(json.loads(line))

    return pd.DataFrame(events)


def clean(df):
    """
    Apply all cleaning steps to the raw DataFrame.

    Args:
        df (pd.DataFrame): Raw event data.

    Returns:
        pd.DataFrame: Cleaned event data.
    """
    initial_count_columns = len(df.columns)
    initial_count_lines = len(df)

    # Keep only relevant columns
    df = df[COLUMNS_KEEP]
    logger.info("Kept %d columns out of %d", len(COLUMNS_KEEP), initial_count_columns)

    # Remove duplicated uid
    df = df.drop_duplicates(subset="uid")
    duplicates_removed = initial_count_lines - len(df)
    if duplicates_removed > 0:
        logger.info("Removed %d duplicates", duplicates_removed)
    else:
        logger.info("No duplicates found")

    # Remove HTML tags from longdescription_fr
    df["longdescription_fr"] = df["longdescription_fr"].apply(strip_html)
    logger.info("Removed HTML tags from longdescription_fr")

    # Extract French labels from JSON fields
    df["status"] = df["status"].apply(extract_fr_label)
    df["attendancemode"] = df["attendancemode"].apply(extract_fr_label)
    logger.info("Extracted French labels from status and attendancemode")

    # Flatten location_coordinates into latitude and longitude
    df["latitude"] = df["location_coordinates"].apply(extract_coordinate, key="lat")
    df["longitude"] = df["location_coordinates"].apply(extract_coordinate, key="lon")

    return df


def save(df):
    """
    Save cleaned DataFrame to Parquet.

    Args:
        df (pd.DataFrame): Cleaned event data.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df.to_parquet(OUTPUT_FILE, index=False)


def main():
    """Load, clean and save event data."""
    logger.info("Loading raw data from %s", INPUT_FILE)
    df = load_raw_data()
    logger.info("Loaded %d events with %d columns", len(df), len(df.columns))

    df = clean(df)

    save(df)
    logger.info("Saved %d cleaned events to %s", len(df), OUTPUT_FILE)


if __name__ == "__main__":
    main()
