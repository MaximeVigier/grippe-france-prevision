"""Exporte les données de la page de présentation (docs/data.json).

Rejoue le backtest du notebook 06 (mêmes modèles, mêmes paramètres) et conserve
les prévisions brutes pour les rendre explorables dans le navigateur.

    .venv/Scripts/python site/build_data.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import backtest, data_loader, models, preprocessing

OUT = ROOT / "docs" / "data.json"


def r(x, n=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def main():
    s = preprocessing.serie_hebdo(3, "PAY").dropna()
    raw = data_loader.load_incidence(3, "PAY")
    lo = pd.to_numeric(raw["inc100_low"], errors="coerce").reindex(s.index)
    hi = pd.to_numeric(raw["inc100_up"], errors="coerce").reindex(s.index)

    data = {"meta": {"debut": str(s.index.min().date()), "fin": str(s.index.max().date()),
                     "n_semaines": int(len(s))}}
    data["serie"] = {"d": [d.strftime("%Y-%m-%d") for d in s.index],
                     "y": [r(v) for v in s], "lo": [r(v) for v in lo], "hi": [r(v) for v in hi]}

    # Saisons (semaine 40 -> semaine 39), alignées pour le graphe « spirale / superposition »
    iso = s.index.isocalendar()
    an = iso["year"].to_numpy()
    sem = iso["week"].to_numpy()
    debut = np.where(sem >= 40, an, an - 1)
    saisons = {}
    for d, v, a, w in zip(s.index, s.values, debut, sem):
        k = f"{a}-{a + 1}"
        saisons.setdefault(k, []).append(r(v))
    pics = []
    for k, vals in saisons.items():
        if len(vals) < 45:
            continue
        arr = np.array([v if v is not None else np.nan for v in vals])
        i = int(np.nanargmax(arr))
        pics.append({"saison": k, "pic": r(arr[i]), "sem": i, "total": r(np.nansum(arr), 0)})
    data["saisons"] = {k: v for k, v in saisons.items() if len(v) >= 45}
    data["pics"] = pics

    # Backtest (identique au notebook 06)
    familles = {"naif": models.SeasonalNaive, "sarima": models.Sarima,
                "fourier": models.FourierArima, "gb": models.gradient_boosting}
    brut = {}
    for nom, ctor in familles.items():
        print("backtest", nom, flush=True)
        brut[nom] = backtest.rolling_origin(ctor, s, debut_test="2016-08-01",
                                            horizons=(1, 2, 3, 4), pas=1, refit_every=52)
    naive = brut["naif"]
    bt = {"dates": None, "reel": None, "prev": {}, "mase": {}, "mae": {}}
    for nom, df in brut.items():
        sc = backtest.scores(df, naive)
        bt["mase"][nom] = [r(v, 3) for v in sc["MASE"]]
        bt["mae"][nom] = [r(v, 2) for v in sc["MAE"]]
        bt["prev"][nom] = {}
        for h in (1, 2, 3, 4):
            d = df[df.horizon == h].set_index("date")
            if bt["dates"] is None and h == 1:
                pass
            bt["prev"][nom][h] = {dd.strftime("%Y-%m-%d"): r(v) for dd, v in d["prev"].items()}
    # axe commun = dates cibles de l'horizon 1
    d1 = naive[naive.horizon == 1]["date"]
    dates = [d.strftime("%Y-%m-%d") for d in d1]
    bt["dates"] = dates
    bt["reel"] = [r(s.loc[d]) for d in d1]
    for nom in bt["prev"]:
        for h in (1, 2, 3, 4):
            m = bt["prev"][nom][h]
            bt["prev"][nom][h] = [m.get(d) for d in dates]
    data["backtest"] = bt
    data["pic_sarima"] = backtest.erreur_pic(brut["sarima"], horizon=1).to_dict("records")

    # Focus COVID : prévision SARIMA faite en septembre 2020
    sar = models.Sarima().fit(s.loc[:"2020-09-01"])
    f = sar.forecast(30)
    data["covid"] = {"hist_d": [d.strftime("%Y-%m-%d") for d in s.loc["2018-06-01":"2020-09-01"].index],
                     "hist_y": [r(v) for v in s.loc["2018-06-01":"2020-09-01"]],
                     "prev_d": [d.strftime("%Y-%m-%d") for d in f.index],
                     "prev_y": [r(v) for v in f],
                     "reel_d": [d.strftime("%Y-%m-%d") for d in s.loc["2020-09-01":"2021-04-01"].index],
                     "reel_y": [r(v) for v in s.loc["2020-09-01":"2021-04-01"]]}

    # Régions (22 anciennes régions Sentinelles) : semaines depuis 2010, taux /100 000
    reg = pd.read_csv(ROOT / "data/raw/sentiweb_inc-3-REG.csv", comment="#")
    reg = reg[reg.geo_insee != 0]
    reg["date"] = reg["week"].apply(data_loader.yearweek_to_date)
    reg["inc100"] = pd.to_numeric(reg["inc100"], errors="coerce")
    reg = reg[reg.date >= "2010-08-01"]
    piv = reg.pivot_table(index="date", columns="geo_insee", values="inc100").sort_index()
    noms = reg.drop_duplicates("geo_insee").set_index("geo_insee")["geo_name"].to_dict()
    data["regions"] = {"dates": [d.strftime("%Y-%m-%d") for d in piv.index],
                       "noms": {str(k): v for k, v in noms.items()},
                       "valeurs": {str(c): [None if np.isnan(v) else int(round(v)) for v in piv[c]]
                                   for c in piv.columns}}

    OUT.parent.mkdir(exist_ok=True)
    txt = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    OUT.write_text(txt, encoding="utf-8")
    # version script : la page s'ouvre aussi en double-cliquant (file://, sans serveur)
    OUT.with_suffix(".js").write_text("window.DATA=" + txt + ";", encoding="utf-8")
    print("écrit", OUT, f"{OUT.stat().st_size / 1e6:.2f} Mo")
    for k, v in bt["mase"].items():
        print(k, v)


if __name__ == "__main__":
    main()
