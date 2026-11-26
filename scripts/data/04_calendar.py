"""Build a daily India calendar table: public holidays, Diwali window, COVID-19 lockdown phases.

Holidays come from the `holidays` package (India, national + major festivals).
Diwali (Lakshmi Puja) dates are hard-coded and cross-checked, since firecracker spikes
are the main reason this table exists. Lockdown phases follow MHA orders.

Output: dataset/metadata/calendar_india.csv  (one row per date, 2015-01-01 .. 2020-12-31)
"""
from pathlib import Path

import holidays
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "dataset" / "metadata" / "calendar_india.csv"

DIWALI = {2015: "2015-11-11", 2016: "2016-10-30", 2017: "2017-10-19",
          2018: "2018-11-07", 2019: "2019-10-27", 2020: "2020-11-14"}

# Ministry of Home Affairs orders (nationwide)
COVID_PHASES = [
    ("2020-03-22", "2020-03-22", "janata_curfew"),
    ("2020-03-25", "2020-04-14", "lockdown_1"),
    ("2020-04-15", "2020-05-03", "lockdown_2"),
    ("2020-05-04", "2020-05-17", "lockdown_3"),
    ("2020-05-18", "2020-05-31", "lockdown_4"),
    ("2020-06-01", "2020-06-30", "unlock_1"),
    ("2020-07-01", "2020-07-31", "unlock_2"),
]


def main():
    dates = pd.date_range("2015-01-01", "2020-12-31", freq="D")
    hol = holidays.country_holidays("IN", years=range(2015, 2021))
    cal = pd.DataFrame({"date": dates})
    cal["holiday_name"] = cal.date.map(lambda d: hol.get(d.date()))
    cal["is_public_holiday"] = cal.holiday_name.notna().astype(int)

    diwali = pd.to_datetime(pd.Series(DIWALI)).reindex(cal.date.dt.year).to_numpy()
    cal["days_from_diwali"] = (cal.date.to_numpy() - diwali).astype("timedelta64[D]").astype(int)
    cal["is_diwali"] = (cal.days_from_diwali == 0).astype(int)
    cal["diwali_window"] = cal.days_from_diwali.between(-3, 3).astype(int)  # Dhanteras .. Bhai Dooj approx.

    cal["covid_phase"] = "pre_covid"
    for start, end, name in COVID_PHASES:
        cal.loc[cal.date.between(start, end), "covid_phase"] = name
    cal.loc[cal.date > COVID_PHASES[-1][1], "covid_phase"] = "unlock_later"
    cal["is_lockdown"] = cal.covid_phase.str.startswith("lockdown").astype(int)

    cal["date"] = cal.date.dt.strftime("%Y-%m-%d")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cal.to_csv(OUT, index=False)
    print(f"wrote {len(cal)} rows; holidays={cal.is_public_holiday.sum()}, lockdown days={cal.is_lockdown.sum()}")
    # sanity: package's Diwali should agree with ours
    pkg = cal[cal.holiday_name.fillna("").str.contains("Diwali|Deepavali")][["date", "holiday_name"]]
    print(pkg.to_string(index=False))


if __name__ == "__main__":
    main()
