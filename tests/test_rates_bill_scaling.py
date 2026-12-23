"""Rate194History.bill_for must scale its per-kWh and tax components.

The measured bill details price three components off usage, not off
the calendar: the MFC charge is a per-kWh rate, the DER charge is a
per-kWh rate, and taxes and adjustments run at a near-constant share
of the pre-tax subtotal (6.95 to 7.15 percent across all 13 stored
periods). Only the basic service charge is fixed for the period.
Pricing a different usage level at a period's rates therefore has to
scale those three components; holding them at the anchor period's
dollar amounts understates a larger bill and overstates a smaller
one, which is exactly the direction that flatters a savings claim
in reverse: a 10 percent usage cut was credited with less saving
than the tariff actually gives.
"""

import pytest

from wattwise.insights import what_if
from wattwise.rates import Rate194History


def _anchor():
    rates = Rate194History()
    bill_date = sorted(rates.periods.keys())[-1]
    return rates, bill_date, rates.periods[bill_date]


def _expected(p, peak_kwh, offpeak_kwh):
    """Hand calculation from the period's own stored rates."""
    total = peak_kwh + offpeak_kwh
    energy = (peak_kwh * (p["del_peak_rate"] + p["sup_peak_rate"])
              + offpeak_kwh * (p["del_offpeak_rate"]
                               + p["sup_offpeak_rate"]))
    subtotal = (p["basic_usd"] + p["mfc_rate"] * total + energy
                + p["der_rate"] * total)
    anchor_energy = (p["peak_kwh"] * (p["del_peak_rate"]
                                      + p["sup_peak_rate"])
                     + p["offpeak_kwh"] * (p["del_offpeak_rate"]
                                           + p["sup_offpeak_rate"]))
    anchor_subtotal = (p["basic_usd"] + p["mfc_rate"] * p["kwh"]
                       + anchor_energy + p["der_rate"] * p["kwh"])
    tax_ratio = p["other_taxes_usd"] / anchor_subtotal
    return subtotal * (1.0 + tax_ratio)


def test_anchor_usage_still_reproduces_every_measured_bill():
    rates = Rate194History()
    assert rates.max_error() <= 0.0051


def test_double_usage_scales_mfc_der_and_taxes():
    rates, bill_date, p = _anchor()
    doubled = rates.bill_for(bill_date, 2 * p["peak_kwh"],
                             2 * p["offpeak_kwh"])
    assert doubled == pytest.approx(
        _expected(p, 2 * p["peak_kwh"], 2 * p["offpeak_kwh"]), abs=0.01)
    # The frozen-component version priced this at $191.48; the tariff
    # arithmetic gives $200.02.
    assert doubled > 199.0


def test_half_usage_scales_down():
    rates, bill_date, p = _anchor()
    halved = rates.bill_for(bill_date, p["peak_kwh"] / 2,
                            p["offpeak_kwh"] / 2)
    assert halved == pytest.approx(
        _expected(p, p["peak_kwh"] / 2, p["offpeak_kwh"] / 2), abs=0.01)
    # Zero usage still owes the basic service charge, plus tax on it.
    assert rates.bill_for(bill_date, 0.0, 0.0) == pytest.approx(
        _expected(p, 0.0, 0.0), abs=0.01)
    assert rates.bill_for(bill_date, 0.0, 0.0) < p["basic_usd"] * 1.10


def test_peak_shift_saving_includes_the_tax_wedge():
    rates, bill_date, p = _anchor()
    premium = (p["del_peak_rate"] + p["sup_peak_rate"]
               - p["del_offpeak_rate"] - p["sup_offpeak_rate"])
    saving = (rates.bill_for(bill_date, p["peak_kwh"], p["offpeak_kwh"])
              - rates.bill_for(bill_date, 0.0, p["kwh"]))
    # Shifting peak kWh off-peak also shrinks the taxed subtotal, so
    # the saving is the premium grossed up by the tax ratio.
    assert saving > p["peak_kwh"] * premium * 1.05


def test_what_if_total_cut_credits_the_full_saving():
    out = what_if(total_cut_pct=10.0)
    # Frozen taxes and per-kWh charges credited only $8.25; the full
    # tariff arithmetic gives $9.10 on the $109.01 anchor bill.
    assert out["total_cut"]["saving_usd"] > 8.60


def test_negative_usage_rejected():
    rates, bill_date, _ = _anchor()
    with pytest.raises(ValueError):
        rates.bill_for(bill_date, -1.0, 100.0)
