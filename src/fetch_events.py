"""
Fetch public events from the Open Agenda API.

Retrieves all events occuring in the Hauts-de-France region with a lastdate_begin within the past year.
The results are saved as a JSON Lines file in data/raw/.

The API has a pagination constraint: offset + limit < 10000.
When a query returns more than 10000 results, it is automatically split into smaller date ranges until each sub-query
fits within the limit.
"""

import json
import logging
import math
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm import tqdm

URL_API = "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/evenements-publics-openagenda/records"

REGION = "Hauts-de-France"
DEPARTMENTS = ["Aisne", "Nord", "Oise", "Pas-de-Calais", "Somme"]

# Max past year events
DATE_MIN = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")

# Pagination settings
PAGE_SIZE = 100
MAX_RESULTS = 10000

# Delay between requests
REQUEST_DELAY = 0.1

# Output path
OUTPUT_DIR = Path("data/raw")
OUTPUT_FILE = OUTPUT_DIR / "events_raw.jsonl"

# Logs path
LOG_DIR = Path("data/logs")

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"{LOG_DIR}/fetch_events.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def create_session():
    """
    Create a requests Session with automatic retry on errors.

    Returns:
        requests.Session: Configured session with retry adapter.
    """

    ses = requests.Session()
    retry_strategy = Retry(
        total = 3,
        backoff_factor = 1,
        connect=3,
        read=3,
        status_forcelist = [429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    ses.mount("https://", adapter)

    return ses

session = create_session()


def get_max_event_date():
    """
    Query the API to find the latest lastdate_begin in the dataset.

    Returns:
        str: The latest date found, in YYYY-MM-DD format, with a
             one-day margin added to ensure the event is included.
    """

    where = f"lower(location_region) = '{REGION.lower()}' AND lastdate_begin >= '{DATE_MIN}'"
    params = {
        "limit": 1,
        "where": where,
        "order_by": "lastdate_begin DESC",
        "select": "lastdate_begin",
    }
    response = session.get(URL_API, params = params, timeout = 30)
    response.raise_for_status()
    results = response.json().get("results", [])

    if not results:
        raise RuntimeError(
            "No events found for the given parameters."
        )

    max_date = datetime.fromisoformat(results[0]["lastdate_begin"])

    # Add one day to ensure last event is included
    end = max_date + timedelta(days=1)

    return end.strftime("%Y-%m-%d")


def get_total_count(where_clause):
    """
    Return the total number of records matching a WHERE clause.

    Args:
        where_clause (str): API filter clause.

    Returns:
        int: Total number of matching records.
    """

    params = {"limit": 0, "where": where_clause}
    response = session.get(URL_API, params = params, timeout = 30)
    response.raise_for_status()

    return response.json().get("total_count", 0)


def fetch_paginated(where_clause, label, total, output_file):
    """
    Fetch all records for a query and write them to a file as JSON Lines.

    Each batch is written to disk immediately to keep memory usage low.

    Args:
        where_clause (str): API filter clause.
        label (str): Label for the progress bar.
        total (int): Expected number of records.
        output_file (file): Open file handle for writing JSON Lines.

    Returns:
        int: Number of events written.
    """

    count = 0

    with tqdm(total = total, desc = label, unit = "event") as progress_bar:
        offset = 0
        while offset < total:
            params = {
                "limit": PAGE_SIZE,
                "offset": offset,
                "where": where_clause,
            }
            response = session.get(URL_API, params = params, timeout = 30)
            response.raise_for_status()
            batch = response.json().get("results", [])

            if not batch:
                break

            for event in batch:
                output_file.write(json.dumps(event, ensure_ascii=False) + "\n")

            count += len(batch)
            progress_bar.update(len(batch))
            offset += PAGE_SIZE
            time.sleep(REQUEST_DELAY)

    return count


def split_date_range_n(date_start, date_end, n):
    """
    Split a date range into n equal sub-ranges.

    Args:
        date_start (str): Start date in YYYY-MM-DD format.
        date_end (str): End date in YYYY-MM-DD format.
        n (int): Number of sub-ranges to create.

    Returns:
        list[str]: List of n+1 boundary dates as YYYY-MM-DD strings.
    """

    start = datetime.strptime(date_start, "%Y-%m-%d")
    end = datetime.strptime(date_end, "%Y-%m-%d")
    step = (end - start) / n

    boundaries = [(start + step * i).strftime("%Y-%m-%d") for i in range(n)]
    boundaries.append(date_end)

    return boundaries


def build_where(department, date_start, date_end):
    """
    Build a WHERE clause for a given department and date range.

    Args:
        department (str): Department name.
        date_start (str): Start date (inclusive) in YYYY-MM-DD format.
        date_end (str): End date (exclusive) in YYYY-MM-DD format.

    Returns:
        str: API filter clause.
    """

    return (
        f"lower(location_region) = '{REGION.lower()}' AND lower(location_department) = '{department.lower()}' "
        f"AND lastdate_begin >= '{date_start}' AND lastdate_begin < '{date_end}'"
    )


def fetch_department(department, date_start, date_end, output_file):
    """
    Fetch all events for a department, splitting by date when needed.

    If the total count exceeds the API pagination limit (10000), the date
    range is split into N sub-ranges proportional to the volume, and each
    sub-range is fetched independently.
    Recursion handles the case where a sub-range still exceeds the limit.

    Args:
        department (str): Department name.
        date_start (str): Start date (inclusive) in YYYY-MM-DD format.
        date_end (str): End date (exclusive) in YYYY-MM-DD format.
        output_file (file): Open file handle for writing JSON Lines.

    Returns:
        int: Number of events written.
    """

    where = build_where(department, date_start, date_end)
    total = get_total_count(where)
    label = f"{department} [{date_start} -> {date_end}]"

    if total == 0:
        logger.info("%s: no events found", label)
        return 0

    if total < MAX_RESULTS:
        logger.info("%s: %d events - fetching", label, total)
        return fetch_paginated(where, label, total, output_file)

    # Number of sub-ranges needed
    n_splits = math.ceil(total / MAX_RESULTS)
    logger.info(
        "%s: %d events exceeds %d limit - splitting into %d ranges",
        label, total, MAX_RESULTS, n_splits
    )

    breakpoints = split_date_range_n(date_start, date_end, n_splits)

    count = 0
    for i in range(len(breakpoints) - 1):
        count += fetch_department(department, breakpoints[i], breakpoints[i + 1], output_file)

    return count


def fetch_all_events(output_file):
    """
    Fetch events from the past year and upcoming.

    Iterates over each valid department.
    Events are written to disk as they are fetched.

    Args:
        output_file (file): Open file handle for writing JSON Lines.

    Returns:
        int: Total number of events written.
    """

    end_date = get_max_event_date()
    logger.info("Latest event date detected: %s", end_date)
    total_count = 0

    for dept in DEPARTMENTS:
        count = fetch_department(dept, DATE_MIN, end_date, output_file)
        total_count += count
        logger.info(
            "%s: fetched %d events (total so far: %d)",
            dept, count, total_count,
        )

    return total_count


def main():
    """Fetch events and save to JSON Lines."""

    logger.info("Starting events fetching for region %s", REGION)
    logger.info("Date filter: lastdate_begin >= %s", DATE_MIN)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
            total = fetch_all_events(file)

        logger.info("Saved %d events to %s", total, OUTPUT_FILE)

    except (RuntimeError, requests.RequestException) as exc:
        logger.error("Event collection failed: %s", exc)


if __name__ == "__main__":
    main()
