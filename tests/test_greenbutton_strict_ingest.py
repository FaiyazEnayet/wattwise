"""Strict Green Button safe ingestion: malformed readings are rejected.

`ingest_greenbutton_xml` is the safe import path: bad export semantics
raise `InvalidExportError` with typed events instead of being repaired
in silence. These tests pin that contract for readings that are
malformed, incomplete, non-finite, mis-scaled or off the hourly grid:
none of them may be dropped, defaulted, floored into an earlier hour or
passed through as infinite energy while the rest of the feed imports
cleanly. Fixtures are hand-built synthetic feeds; no measured data.
"""

import pytest

from wattwise.contracts import DataQualityKind, InvalidExportError
from wattwise.greenbutton import ingest_greenbutton_xml

# 1767225600 = 2026-01-01 00:00:00 UTC, on the hourly grid.
H0 = 1767225600
H1 = H0 + 3600


def _feed(readings, multiplier="0"):
    """Green Button feed from raw (start, duration, value) text fields.

    A field of None omits the element entirely.
    """
    entries = []
    for start, duration, value in readings:
        period = ""
        if start is not None:
            period += f"<espi:start>{start}</espi:start>"
        if duration is not None:
            period += f"<espi:duration>{duration}</espi:duration>"
        reading = (
            "<espi:IntervalReading>"
            f"<espi:timePeriod>{period}</espi:timePeriod>")
        if value is not None:
            reading += f"<espi:value>{value}</espi:value>"
        reading += "</espi:IntervalReading>"
        entries.append(reading)
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:espi="http://naesb.org/espi">'
        "<entry><content><espi:IntervalBlock>"
        + "".join(entries)
        + "<espi:readingType><espi:powerOfTenMultiplier>"
        + multiplier
        + "</espi:powerOfTenMultiplier></espi:readingType>"
        "</espi:IntervalBlock></content></entry></feed>")


def _kinds(excinfo):
    return [event.kind for event in excinfo.value.events]


@pytest.mark.parametrize("readings", [
    [(H0, 3600, "abc"), (H1, 3600, 800)],        # unparseable value
    [(H0, 3600, None), (H1, 3600, 800)],         # missing value
    [("abc", 3600, 1250), (H1, 3600, 800)],      # unparseable start
    [(None, 3600, 1250), (H1, 3600, 800)],       # missing start
    [(H0, "abc", 1250), (H1, 3600, 800)],        # unparseable duration
    [(H0, None, 1250), (H1, 3600, 800)],         # missing duration
    [(f"{H0}.5", 3600, 1250), (H1, 3600, 800)],  # fractional epoch start
])
def test_malformed_reading_rejected_not_dropped(readings):
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_greenbutton_xml(_feed(readings))
    assert DataQualityKind.INVALID_EXPORT in _kinds(excinfo)


@pytest.mark.parametrize("value", ["inf", "-inf", "1e400"])
def test_non_finite_value_rejected(value):
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_greenbutton_xml(_feed([(H0, 3600, value), (H1, 3600, 800)]))
    assert DataQualityKind.INVALID_EXPORT in _kinds(excinfo)


@pytest.mark.parametrize("multiplier", ["abc", "1.5", "999999", "-999999"])
def test_invalid_multiplier_rejected_not_defaulted(multiplier):
    # A guessed multiplier of 0 rescales every reading in the block, so
    # an unparseable or unrepresentable one rejects the feed outright.
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_greenbutton_xml(
            _feed([(H0, 3600, 1250)], multiplier=multiplier))
    assert DataQualityKind.INVALID_EXPORT in _kinds(excinfo)


@pytest.mark.parametrize("offset", [30, 1800, 3599])
def test_off_grid_start_rejected_not_shifted(offset):
    # Flooring a 19:30 start into the 19:00 hour moves energy across
    # price boundaries; the hourly grid refuses it instead.
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_greenbutton_xml(
            _feed([(H0 + offset, 3600, 1250), (H1 + offset, 3600, 800)]))
    assert DataQualityKind.TIME_UNIT_MISMATCH in _kinds(excinfo)


def test_epoch_out_of_range_rejected_with_typed_error():
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_greenbutton_xml(
            _feed([(99999999999999999, 3600, 1250), (H1, 3600, 800)]))
    assert DataQualityKind.INVALID_EXPORT in _kinds(excinfo)


def test_every_malformed_reading_is_reported():
    readings = [(H0, 3600, "abc"), (H1, None, 800), (H1 + 3600, 3600, 900)]
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_greenbutton_xml(_feed(readings))
    assert _kinds(excinfo).count(DataQualityKind.INVALID_EXPORT) == 2


def test_malformed_xml_rejected_with_typed_error():
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_greenbutton_xml(_feed([(H0, 3600, 1250)])[:120])
    assert DataQualityKind.INVALID_EXPORT in _kinds(excinfo)


def test_valid_feed_unchanged():
    series, report = ingest_greenbutton_xml(
        _feed([(H0, 3600, 1250), (H1, 7200, 2000)], multiplier="-3"))
    assert list(series) == pytest.approx([0.00125, 0.001, 0.001])
    assert report["rows"] == 3
    assert report["missing_hours"] == []
