"""
validate.py - are the explanations trustworthy?   Run: python -m src.validate

Checks (all on the 28 test days, for the selected model AND the baseline):
  A. No leakage     Rebuild the day's inputs after blanking every number from that
                    day onward (rentals and weather). Inputs and explanation text
                    must be identical -> the explanation cannot use the future.
  B. Adds up        typical day + the four reasons == the model's forecast.
  C. Cited reasons  For each reason the text cites, switch ONLY that reason back
                    to "typical" and re-run the model. The forecast must move in the
                    direction (and about the size) the text claimed.
  D. What-if        Make it colder / rainy / a holiday on a working day. The model
                    should move the way common sense says; the baseline should not
                    move for weather (and the text says it ignores weather).
  E. Plain language No internal feature names in any operator-facing text.
"""
import json, re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import features as F, explain as E
from .models import Baseline

BANNED = [r"\blag_\d+", r"\bhum\b", r"\bhum_p\b", r"\btemp_p\b", r"\btemp_clim\b", r"\bwind_p\b",
          r"\bwsit_p\b", r"\bweathersit\b", r"\bworkingday\b", r"\bsame_hr_4wk\b",
          r"\byday_mean\b", r"\bwindspeed\b", r"\bdow\b", r"\bshap", r"\bcnt\b"]


def all_text(r):
    parts = [r["day_text"], r["ignored_text"], r["weather_note"]] + r["day_bullets"] + r["flags"] + r["recommendation"]
    for p in r["peaks"]:
        parts += [p["label"]] + p["bullets"]
    return "\n".join(parts)


def main(out="outputs", data="data/hour.csv"):
    out = Path(out)
    meta = json.loads((out / "meta.json").read_text())
    df = F.load(data)
    ts = pd.Timestamp(meta["test_start"])
    clim = F.compute_clim(df, ts)
    X = F.build(df, clim)
    days = pd.date_range(ts, periods=F.TEST_DAYS)
    cal_path = out / "confidence_calibration.json"
    calib = json.loads(cal_path.read_text()) if cal_path.exists() else None
    pred = pd.read_csv(out / "predictions_test.csv", index_col=0, parse_dates=True)
    conf_rows = []
    blank = ["cnt", "temp", "hum", "windspeed", "weathersit"]

    leak_ok = text_same = 0
    add_err = {"gbm": 0.0, "baseline": 0.0}
    cf_rows, scen_rows, lint = [], [], []
    for day in days:
        idx = pd.date_range(day, periods=24, freq="h")
        Xd = X.loc[idx]
        # --- A. leakage: blank the day and everything after it, rebuild
        dft = df.copy()
        dft.loc[day:, blank] = np.nan
        Xt = F.build(dft, clim)
        leak_ok += int(np.allclose(Xd.to_numpy(float), Xt.loc[idx].to_numpy(float), equal_nan=True))
        gbm = joblib.load(out / "models" / f"gbm_{day:%Y-%m-%d}.joblib")
        preds = {"gbm": gbm.predict, "baseline": Baseline().predict}
        same = True
        for key, pf in preds.items():
            r = E.explain_day(pf, Xd, E.make_context(df, X, day, calib))
            r2 = E.explain_day(pf, Xt.loc[idx], E.make_context(dft, Xt, day, calib))
            same &= (all_text(r) == all_text(r2))
            # --- B. adds up
            add_err[key] = max(add_err[key], float(np.abs(r["typ"] + r["phi"].sum(1) - r["fc"]).max()))
            # --- E. plain language
            lint += [pat for pat in BANNED if re.search(pat, all_text(r), flags=re.I)]
            # --- C. cited reasons
            x = r["x"]; ref = r["ref"]; fc = r["fc"]
            marg = E.marginal_effects(pf, x, ref, fc)
            thr = E.cite_threshold(fc)
            for gi, g in enumerate(r["names"]):
                cited = np.abs(r["phi"][:, gi]) >= thr
                for h in np.where(cited)[0]:
                    cf_rows.append(dict(model=key, reason=g, day=str(day.date()), hour=int(h),
                                        claimed=r["phi"][h, gi], moved=marg[h, gi]))
            # --- D. what-if scenarios
            base_total = fc.sum()
            commute = [7, 8, 9, 17, 18, 19]
            for name, z, expect in [
                ("colder by 8°C", E.scenario(x, temp_c=-8), "down"),
                ("rain or snow", E.scenario(x, wsit=3), "down"),
                ("holiday on a working day", E.scenario(x, holiday=True), "down_commute")]:
                if name.startswith("holiday") and x["workingday"].iloc[0] == 0:
                    continue
                new = np.asarray(pf(z), dtype=float)
                chg = new[commute].sum() - fc[commute].sum() if expect == "down_commute" else new.sum() - base_total
                scen_rows.append(dict(model=key, scenario=name, day=str(day.date()), change=float(chg)))
        text_same += int(same)
        # --- F. confidence level vs the error that really happened
        x0 = Xd.reset_index(drop=True)
        ctx0 = E.make_context(df, X, day, calib)
        level, _ = E.assess_confidence(day, x0, ctx0)
        a_ = pred.loc[idx, "actual"]; ok_ = a_.notna()
        err = 100 * (pred.loc[idx, "gbm"][ok_] - a_[ok_]).abs().sum() / a_[ok_].sum()
        conf_rows.append(dict(date=str(day.date()), confidence=level,
                              unusual=",".join(sorted({c for c, _, _ in E.day_flags(day, x0, ctx0)})) or "none",
                              error_pct_of_demand=round(float(err), 1)))

    cf = pd.DataFrame(cf_rows)
    cf["sign_ok"] = np.sign(cf.claimed) == np.sign(cf.moved)
    cf["rel_gap"] = (cf.moved - cf.claimed).abs() / cf.claimed.abs()
    cf_sum = (cf.groupby(["model", "reason"])
                .agg(times_cited=("sign_ok", "size"), direction_correct_pct=("sign_ok", lambda s: 100 * s.mean()),
                     median_size_gap_pct=("rel_gap", lambda s: 100 * s.median())).round(1).reset_index())
    sc = pd.DataFrame(scen_rows)
    sc_sum = (sc.groupby(["model", "scenario"])
                .agg(days=("change", "size"), share_moving_down_pct=("change", lambda s: 100 * (s < -0.5).mean()),
                     median_change=("change", "median"), largest_abs_change=("change", lambda s: s.abs().max()))
                .round(1).reset_index())
    conf = pd.DataFrame(conf_rows)
    conf.to_csv(out / "validation_confidence.csv", index=False)
    conf_sum = (conf.groupby("confidence").agg(days=("date", "size"), mean_error_pct=("error_pct_of_demand", "mean"))
                    .round(1).reset_index())
    summary = dict(
        confidence_by_level=conf_sum.to_dict("records"),
        leakage_inputs_identical=f"{leak_ok}/{len(days)} days",
        explanation_text_identical_without_future=f"{text_same}/{len(days)} days",
        additivity_max_error_rentals={k: float(f"{v:.2e}") for k, v in add_err.items()},
        feature_names_found_in_text=len(lint),
        cited_reasons=cf_sum.to_dict("records"),
        what_if=sc_sum.to_dict("records"))
    (out / "validation_summary.json").write_text(json.dumps(summary, indent=2))
    cf_sum.to_csv(out / "validation_cited_reasons.csv", index=False)
    sc_sum.to_csv(out / "validation_what_if.csv", index=False)

    print("A. No leakage -> inputs identical:", summary["leakage_inputs_identical"],
          "| explanation text identical:", summary["explanation_text_identical_without_future"])
    print("B. Adds up -> max error (rentals):", summary["additivity_max_error_rentals"])
    print("E. Feature names found in text:", len(lint))
    print("\nF. Confidence vs real error (28 test days):\n", conf_sum.to_string(index=False))
    print("   Level by day:", " ".join(f"{r['date'][8:]}:{r['confidence'][0]}" for r in conf_rows))
    print("\nC. Cited reasons (switch only that reason to 'typical'):\n", cf_sum.to_string(index=False))
    print("\nD. What-if scenarios:\n", sc_sum.to_string(index=False))


if __name__ == "__main__":
    main()