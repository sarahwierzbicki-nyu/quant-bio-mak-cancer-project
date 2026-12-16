# %%

 #Based on data and model from 10.1038/s44320-025-00150-0

# %%

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.integrate as ode
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.optimize import differential_evolution

RANDOM_SEED = 47320218
PROJECT = Path("/Users/fatmaalrebh/methods-2026/project")   # data files and the authors' code live here
KILL_CAP = 1000   # upper limit on the kill rates kA and kN (per day)

# %%
# ============================================
# PLOT STYLING
# ============================================

plt.rcParams["figure.dpi"] = 300

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 12
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10
plt.rcParams["legend.fontsize"] = 10
plt.rcParams["lines.linewidth"] = 1.5
plt.rcParams["lines.markersize"] = 6

# %%
fig1b = pd.read_excel(PROJECT / "Fig_1B_data_points_83538.xlsx", index_col=0)
fig1d = pd.read_excel(PROJECT / "Fig_1D_data_points_83541.xlsx", index_col=0)
fig5b = pd.read_excel(PROJECT / "Fig_5B_data_points.xlsx", index_col=0)

data = {
    ("TRAIL", "Repeated"): fig1b["R"].to_numpy() / 100,
    ("TRAIL", "Resting"): fig1b["Rest"].to_numpy() / 100,
    ("TRAIL", "Sustained"): fig1b["Sust"].to_numpy() / 100,
    ("TBQ", "Repeated"): fig1d["R"].to_numpy() / 100,
    ("TBQ", "Resting"): fig1d["Rest"].to_numpy() / 100,
    ("TBQ", "Sustained"): fig1d["Sust"].to_numpy() / 100,
    ("5B", "Repeated"): fig5b["Rep"].to_numpy() / 100,
    ("5B", "Alternated"): fig5b["Alt"].to_numpy() / 100,
}

SCHEDULES = {
    ("TRAIL", "Repeated"): ["TRAIL", "TRAIL", "TRAIL"],
    ("TRAIL", "Resting"): ["TRAIL", "wash", "TRAIL"],
    ("TRAIL", "Sustained"): ["TRAIL", "none", "none"],
    ("TBQ", "Repeated"): ["TBQ", "TBQ", "TBQ"],
    ("TBQ", "Resting"): ["TBQ", "wash", "TBQ"],
    ("TBQ", "Sustained"): ["TBQ", "none", "none"],
    ("5B", "Repeated"): ["TRAIL", "TRAIL", "TRAIL", "TRAIL"],
    ("5B", "Alternated"): ["TRAIL", "TBQ", "TRAIL", "TBQ"],
}
REGIMENS_1 = ["Repeated", "Resting", "Sustained"]
REGIMENS_5B = ["Repeated", "Alternated"]

# %%
beta0_fig1 = 0.0733260495398195     # ST_5
beta0_fig5B = 0.06488906250000012   # ST_3
g_fig1 = 24 * beta0_fig1 / (beta0_fig1 + 1)
g_fig5B = 24 * beta0_fig5B / (beta0_fig5B + 1)
print(f"g (Fig 1) = {g_fig1:.3f} per day,  g (Fig 5B) = {g_fig5B:.3f} per day")

# %%
def dydt_cancer(t, y, g, kA, kN, aAN, aNA, aAT, aTA, aNT, aTN):
    A, N, T, D = y
    space = 1 - (A + N + T)   # free space in the dish; cells can only grow if there's free space
    dAdt = g * A * space - (aAN + aAT) * A + aNA * N + aTA * T - kA * A
    dNdt = g * N * space - (aNA + aNT) * N + aAN * A + aTN * T - kN * N
    dTdt = g * T * space - (aTA + aTN) * T + aAT * A + aNT * N
    dDdt = kA * A + kN * N
    return dAdt, dNdt, dTdt, dDdt

def run_cancer(schedule, parameters, y0, killA, killN, steps=25):
    times, states = [], []
    y = y0
    for day, drug in enumerate(schedule):
        kA = killA if drug == "TRAIL" else 0   # the drug kills only on the day it is given
        kN = killN if drug == "TBQ" else 0
        t_eval = np.linspace(day, day + 1, steps)
        # LSODA copes with very fast kill rates (a stiff system) far quicker than the default
        solved = ode.solve_ivp(dydt_cancer, (day, day + 1), y, t_eval=t_eval, method="LSODA",
                               args=(parameters["g"], kA, kN, parameters["aAN"], parameters["aNA"],
                                     parameters["aAT"], parameters["aTA"], parameters["aNT"], parameters["aTN"]))
        times.append(solved.t)
        states.append(solved.y)
        y = solved.y[:, -1]    # end of today is the start of tomorrow
    return np.concatenate(times), np.hstack(states)

def shade_drugs(ax, schedule):
    colors = {"TRAIL": "tab:blue", "TBQ": "tab:orange"}
    for day, drug in enumerate(schedule):
        if drug in colors:
            ax.axvspan(day, day + 1, color=colors[drug], alpha=0.1, lw=0)


# %%
def one_drug_start(drug, out, back):
    d0 = data[(drug, "Repeated")][0]
    sens = back / (out + back) if out + back > 0 else 1.0
    if drug == "TRAIL":
        return [sens * d0, 0.0, (1 - sens) * d0, 0.0]
    return [0.0, sens * d0, (1 - sens) * d0, 0.0]

def original_one_drug(x, drug):
    out, back, kill = x
    P = {"g": g_fig1, "aAN": 0, "aNA": 0, "aAT": 0, "aTA": 0, "aNT": 0, "aTN": 0}
    if drug == "TRAIL":
        P["aAT"], P["aTA"] = out, back
        return P, one_drug_start(drug, out, back), kill, 0
    P["aNT"], P["aTN"] = out, back
    return P, one_drug_start(drug, out, back), 0, kill

def original_residuals(x, drug):
    P, y0, kA, kN = original_one_drug(x, drug)
    res = []
    for reg in REGIMENS_1:
        t, y = run_cancer(SCHEDULES[(drug, reg)], P, y0, kA, kN, steps=2)
        living = y[:3].sum(axis=0)[1::2]                  # end of each day: 24, 48, 72 h
        res.append(100 * (living - data[(drug, reg)][1:]))  # in % of dish
    return np.concatenate(res)

def cost(x, residuals, *args):
    return np.sum(residuals(x, *args) ** 2)

def rmse_0_72(res):
    return np.sqrt(np.sum(res ** 2) / 12)

# %%
original_fit = {}
for drug in ["TRAIL", "TBQ"]:
    result = differential_evolution(cost, bounds=[(0, 10), (0, 10), (0.1, KILL_CAP)], args=(original_residuals, drug),
                                    seed=RANDOM_SEED, maxiter=200, popsize=15, tol=1e-10, polish=True)
    original_fit[drug] = result.x
    print(f"{drug}: out = {result.x[0]:.3f}, back = {result.x[1]:.3f}, kill = {result.x[2]:.1f} per day, "
          f"RMSE = {rmse_0_72(original_residuals(result.x, drug)):.2f}")
=================================

# %%
def couple(out_A, back_A, out_N, back_N, g):
    fN = back_N / (back_N + out_N) if back_N + out_N > 0 else 0.5
    return {"g": g, "aAN": out_A * fN, "aAT": out_A * (1 - fN), "aNA": back_A, "aTA": back_A, "aNT": out_N, "aTN": back_N}

def drug_free_split(P):
    Q = np.array([[-(P["aAN"] + P["aAT"]), P["aAN"], P["aAT"]],
                  [P["aNA"], -(P["aNA"] + P["aNT"]), P["aNT"]],
                  [P["aTA"], P["aTN"], -(P["aTA"] + P["aTN"])]])
    M = np.vstack([Q.T, np.ones(3)])
    share = np.linalg.lstsq(M, np.array([0, 0, 0, 1.0]), rcond=None)[0]
    share = np.clip(share, 0, None)
    return share / share.sum()

def start_5B(P):
    return list(data[("5B", "Repeated")][0] * drug_free_split(P)) + [0.0]

out_A, back_A, kA_fit = original_fit["TRAIL"]
out_N, back_N, kN_fit = original_fit["TBQ"]
parameters_original = couple(out_A, back_A, out_N, back_N, g_fig5B)
print("Original model, drug-free split at 0 h (A, N, T):", np.round(drug_free_split(parameters_original), 3))

# %%
sys.path.insert(0, str(PROJECT))
from simulation import models, solvers

vA = pd.read_excel(PROJECT / "Model_3_A.xlsx", index_col=0)["final_value"]
vN = pd.read_excel(PROJECT / "Model_2_N.xlsx", index_col=0)["final_value"]
hill = pd.read_excel(PROJECT / "beta_0_parameters_for_Hill_proliferation.xlsx", index_col=0)

def their_function(name):
    if "activation" in str(name):
        return models.parameter_activation
    if "inhibition" in str(name):
        return models.parameter_inhibition
    return models.parameter_constant

rep, alt = fig5b["Rep"].to_numpy(), fig5b["Alt"].to_numpy()   # % of dish, as their code uses
authors_args = {
    "X0": rep[0], "S0_TRAIL_prop": 1 - rep[1] / rep[0], "S0_TBQ_prop": (rep[1] - alt[2]) / rep[0],
    "beta_0": float(hill.loc["ST_3", "beta_0_Hill"]), "n": float(hill.loc["ST_3", "n_Hill"]),
    "TRAIL": 20, "TBQ": 20,
    "TRAIL_switching_rate_st": float(vA["switching_rate_st"]), "TRAIL_switching_rate_ts": float(vA["switching_rate_ts"]),
    "TBQ_switching_rate_st": float(vN["switching_rate_st"]), "TBQ_switching_rate_ts": float(vN["switching_rate_ts"]),
    "TRAIL_sensitivity_rate_st": float(vA["sensitivity_rate_st"]), "TRAIL_sensitivity_rate_ts": float(vA["sensitivity_rate_ts"]),
    "TBQ_sensitivity_rate_st": float(vN["sensitivity_rate_st"]), "TBQ_sensitivity_rate_ts": float(vN["sensitivity_rate_ts"]),
    "sensitivity_rate_beta_0": float(vA["sensitivity_rate_beta_0"]), "sensitivity_rate_n": float(vA["sensitivity_rate_n"]),
    "sensitivity_rate_TBQ_from_TRAIL": 0.05,
    "TRAIL_reset_speed_st": float(vA["reset_speed_st"]), "TRAIL_reset_speed_ts": float(vA["reset_speed_ts"]),
    "TBQ_reset_speed_st": float(vN["reset_speed_st"]), "TBQ_reset_speed_ts": float(vN["reset_speed_ts"]),
    "reset_speed_beta_0": float(vA["reset_speed_beta_0"]), "reset_speed_n": float(vA["reset_speed_n"]),
    "reset_speed_TBQ_from_TRAIL": 9,
    "drug_impact_on_beta_0_fct": their_function(vA["drug_impact_on_beta_0_fct"]),
    "drug_impact_on_n_fct": their_function(vA["drug_impact_on_n_fct"]),
    "TRAIL_impact_on_switching_rate_st_fct": their_function(vA["drug_impact_on_switching_rate_st_fct"]),
    "TRAIL_impact_on_switching_rate_ts_fct": their_function(vA["drug_impact_on_switching_rate_ts_fct"]),
    "TBQ_impact_on_switching_rate_st_fct": their_function(vN["drug_impact_on_switching_rate_st_fct"]),
    "TBQ_impact_on_switching_rate_ts_fct": their_function(vN["drug_impact_on_switching_rate_ts_fct"]),
    "TRAIL_degradation_rate": float(vA["cytotoxic_drug_degradation_rate"]),
    "TBQ_degradation_rate": float(vN["cytotoxic_drug_degradation_rate"]),
    "drug_dynamic_function": models.cytotoxic_drug_dynamic_decreasing_several_drug_input,
    "S_TRAIL_to_S_TBQ": True, "memory_effect": True,
}

AUTHOR_TIMES = {"Repeated": {"TRAIL": [1, 25, 49, 73], "TBQ": []},
                "Alternated": {"TRAIL": [1, 49], "TBQ": [25, 73]}}

def run_authors(reg):
    """Returns time (days) and A, N, T, D (fraction of dish), from day 1 as in their Fig 6."""
    tm = AUTHOR_TIMES[reg]
    sol, pieces = solvers.solve_model_with_2_drugs(0, 74, time_death_TRAIL=tm["TRAIL"], time_death_TBQ=tm["TBQ"],
                                                    TRAIL_input_time=tm["TRAIL"], TBQ_input_time=tm["TBQ"], print_=False, **authors_args)
    killed = {}
    for piece in pieces.values():
        t_kill = piece["time"][1]
        before = piece["sol"].iloc[-1]   # just before the kill
        killed[t_kill] = 0.0
        if t_kill in tm["TRAIL"]:
            killed[t_kill] += before["S_TRAIL"]
        if t_kill in tm["TBQ"]:
            killed[t_kill] += before["S_TBQ"]
    t_h = sol["Time"].to_numpy()
    keep = t_h >= 1
    D = [sum(v for tk, v in killed.items() if tk <= th) for th in t_h[keep]]
    y = np.array([sol["S_TRAIL"].to_numpy()[keep], sol["S_TBQ"].to_numpy()[keep], sol["T"].to_numpy()[keep], D]) / 100
    return (t_h[keep] + 23) / 24, y   # their t = 1 h <-> 24 h

authors_curves = {reg: run_authors(reg) for reg in REGIMENS_5B}
=================================

"""
CONCEPT: Same states, two models
Our coupled model runs from 0 h (32.8 % of the dish, at its drug-free split).
Theirs starts at their t = 1 h, which stands for our 24 h, so their curves start at day 1.
RMSE per state: ours minus theirs every hour from 24 to 96 h, in % of dish
(at whole days, their value right after the kill).
"""

# %%
HOURS = np.arange(24, 97)

def ours_hourly(reg):
    t, y = run_cancer(SCHEDULES[("5B", reg)], parameters_original, start_5B(parameters_original), kA_fit, kN_fit, steps=25)
    rows = [np.where(np.isclose(t, h / 24))[0][-1] for h in HOURS]
    return 100 * y[:, rows].T 

def theirs_hourly(reg):
    t, y = authors_curves[reg]
    out = []
    for h in HOURS:
        same = np.where(np.isclose(t, h / 24))[0]
        if len(same) > 0:
            out.append(y[:, same[-1]]) 
        else:
            out.append([np.interp(h / 24, t, y[k]) for k in range(4)])
    return 100 * np.array(out)

gap = {reg: ours_hourly(reg) - theirs_hourly(reg) for reg in REGIMENS_5B}
rmse_states = pd.DataFrame(index=["A", "N", "T", "D", "A + N + T"], columns=["Repeated", "Alternated", "Total"], dtype=float)
for k, s in enumerate("ANTD"):
    for reg in REGIMENS_5B:
        rmse_states.loc[s, reg] = np.sqrt(np.mean(gap[reg][:, k] ** 2))
    rmse_states.loc[s, "Total"] = np.sqrt(np.mean(np.concatenate([gap[reg][:, k] for reg in REGIMENS_5B]) ** 2))
for reg in REGIMENS_5B:
    rmse_states.loc["A + N + T", reg] = np.sqrt(np.mean(gap[reg][:, :3] ** 2))
rmse_states.loc["A + N + T", "Total"] = np.sqrt(np.mean(np.concatenate([gap[reg][:, :3] for reg in REGIMENS_5B]) ** 2))
print("RMSE against the authors' model, every hour 24-96 h (% of dish):")
print(rmse_states.round(2))

# %%
def states_hourly(t, y):
    """A, N, T, D (% of dish) every hour from 24 to 96 h; at whole days, the last value (their post-kill state)."""
    out = []
    for h in HOURS:
        same = np.where(np.isclose(t, h / 24))[0]
        if len(same) > 0:
            out.append(y[:, same[-1]])
        else:
            out.append([np.interp(h / 24, t, y[k]) for k in range(4)])
    return 100 * np.array(out)

names = {"A": "A, apoptosis-vulnerable", "N": "N, necroptosis-vulnerable", "T": "T, tolerant", "D": "Dead"}
colors = {"A": "tab:blue", "N": "tab:orange", "T": "tab:red", "D": "tab:gray"}
fig, axes = plt.subplots(figsize=(11, 13), nrows=4, ncols=2, sharex=True, sharey="row")
for c, reg in enumerate(REGIMENS_5B):
    t, y = run_cancer(SCHEDULES[("5B", reg)], parameters_original, start_5B(parameters_original), kA_fit, kN_fit, steps=97)
    ta, ya = authors_curves[reg]
    gap = states_hourly(t, y) - states_hourly(ta, ya)
    for r, s in enumerate("ANTD"):
        ax = axes[r, c]
        shade_drugs(ax, SCHEDULES[("5B", reg)])
        ax.plot(t, 100 * y[r], color=colors[s], label="our model (Q3 prediction)")
        ax.plot(ta, 100 * ya[r], ":", color=colors[s], lw=2, label="Peyre et al.")
        ax.set_title(f"{names[s]}: {reg}  (RMSE {np.sqrt(np.mean(gap[:, r] ** 2)):.2f})")
        ax.legend(loc="upper left")
    axes[3, c].set_xlabel("Time (days)")
for r in range(4):
    axes[r, 0].set_ylabel("% of dish")
fig.suptitle("Q3: Fig 1 fit, coupled, predicting Fig 5B states")
sns.despine()
plt.tight_layout()
plt.savefig("fig_q3_states_vs_authors.png", bbox_inches="tight")
plt.show()

# %%
def living_at_days(t, y):
    rows = [np.where(np.isclose(t, d))[0][-1] for d in [1, 2, 3, 4]]   # whole days: last value (their post-kill state)
    return 100 * y[:3, rows].sum(axis=0)

rmse_data = pd.DataFrame(index=["Our prediction", "Peyre et al."], columns=["Repeated", "Alternated", "Both"], dtype=float)
fig, axes = plt.subplots(figsize=(13, 5), ncols=2, sharey=True)
gaps = {"Our prediction": [], "Peyre et al.": []}
for c, reg in enumerate(REGIMENS_5B):
    ax = axes[c]
    shade_drugs(ax, SCHEDULES[("5B", reg)])
    t, y = run_cancer(SCHEDULES[("5B", reg)], parameters_original, start_5B(parameters_original), kA_fit, kN_fit, steps=97)
    ta, ya = authors_curves[reg]
    measured = 100 * data[("5B", reg)]
    ax.plot(t, 100 * y[:3].sum(axis=0), color="black", lw=2, label="Our model (Q3 prediction)")
    ax.plot(ta, 100 * ya[:3].sum(axis=0), ":", color="black", lw=2, label="Peyre et al. (model)")
    ax.plot(np.arange(5), measured, "ko", mfc="white", ms=8, zorder=5, label="Peyre et al. (data)")
    for name, living in [("Our prediction", living_at_days(t, y)), ("Peyre et al.", living_at_days(ta, ya))]:
        gap = living - measured[1:]
        gaps[name].append(gap)
        rmse_data.loc[name, reg] = np.sqrt(np.mean(gap ** 2))
        ax.set_title(f"Fig 5B: {reg}  (RMSE ours {rmse_data.loc['Our prediction', reg]:.2f}, Peyre {rmse_data.loc['Peyre et al.', reg]:.2f})")
    ax.set_xlabel("Time (days)")
    ax.set_xlabel("Time (days)")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylim(0, 50)
for name in gaps:
    rmse_data.loc[name, "Both"] = np.sqrt(np.mean(np.concatenate(gaps[name]) ** 2))
axes[0].set_ylabel("Living cells, A + N + T (% of dish, log scale)")
axes[1].legend(bbox_to_anchor=(1.02, 0.5), loc="center left")
sns.despine()
plt.tight_layout()
plt.savefig("fig_q3_living_vs_fig5B.png", bbox_inches="tight")
plt.show()
print("RMSE of living cells against the Fig 5B data, 24-96 h (% of dish):")
print(rmse_data.round(2))
rmse_data.round(3).to_csv("q3_living_rmse_vs_data.csv")

# %%
# %%
split = drug_free_split(parameters_original)
parameter_table = pd.DataFrame([
    ["out_A (A -> tolerant)", "TRAIL fit, Fig 1B", "fitted", out_A, "per day"],
    ["back_A (tolerant -> A)", "TRAIL fit, Fig 1B", "fitted", back_A, "per day"],
    ["kA (TRAIL kill)", "TRAIL fit, Fig 1B", "fitted", kA_fit, "per day"],
    ["out_N (N -> T)", "TBQ fit, Fig 1D", "fitted", out_N, "per day"],
    ["back_N (T -> N)", "TBQ fit, Fig 1D", "fitted", back_N, "per day"],
    ["kN (TBQ kill)", "TBQ fit, Fig 1D", "fitted", kN_fit, "per day"],
    ["fN = back_N / (back_N + out_N)", "TBQ balance", "derived", back_N / (back_N + out_N), "share"],
    ["aAN = out_A * fN", "coupled", "derived", parameters_original["aAN"], "per day"],
    ["aAT = out_A * (1 - fN)", "coupled", "derived", parameters_original["aAT"], "per day"],
    ["aNA = back_A", "coupled", "derived", parameters_original["aNA"], "per day"],
    ["aTA = back_A", "coupled", "derived", parameters_original["aTA"], "per day"],
    ["aNT = out_N", "coupled", "derived", parameters_original["aNT"], "per day"],
    ["aTN = back_N", "coupled", "derived", parameters_original["aTN"], "per day"],
    ["g (Fig 5B growth)", "authors' growth fit, ST_3", "fixed", g_fig5B, "per day"],
    ["start A", "drug-free split", "derived", 100 * split[0], "% of cells"],
    ["start N", "drug-free split", "derived", 100 * split[1], "% of cells"],
    ["start T", "drug-free split", "derived", 100 * split[2], "% of cells"],
], columns=["parameter", "from", "type", "value", "unit"])
pd.set_option("display.width", 120)
print(parameter_table.to_string(index=False, formatters={"value": "{:.4g}".format}))
parameter_table.to_csv("q3_parameters.csv", index=False)
rmse_states.round(3).to_csv("q3_states_rmse_vs_authors.csv")
