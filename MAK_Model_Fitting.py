# %%
"""
This was fitted using the data in biostudies:S-SCDT-10_1038-S44320-025-00150-0,
combined with cell states predicted by https://doi.org/10.1038/s44320-025-00150-0
using their model (GitLab: https://gitlab.inria.fr/jrxlab/phenotypic_switch_model)

  Part 2  Data, our model, and the Peyre et al. model
  Q1: Can our model reproduce the cell states the authors' model predicts?
  Q2: Can our model predict the multi-drug response from single-drug experiments?
"""

import numpy as np
import pandas as pd
import scipy.integrate as ode
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.optimize import differential_evolution   # searches a range instead of starting optimization at a single value
import sys
from pathlib import Path

RANDOM_SEED = 47320218
PROJECT = Path("/Users/fatmaalrebh/methods-2026/project")   # data files and authors' code (used to reconstitute their cell states)
KILL_CAP = 1000   # upper limit on the kill rates kA and kN (per day); 1000 is essentially instantaneous killing

# %%
# ============================================
# PLOT STYLING
# ============================================

plt.rcParams["figure.dpi"] = 300
# Uses the first font your computer has: Helvetica (Mac), Arial (Windows), or
# DejaVu Sans (ships with matplotlib, so Linux/WSL always has it)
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
# ============================================
# The Data
# ============================================

"""
Fig 1B: TRAIL, Fig 1D: TBQ (Repeated, Resting, Sustained), at 0, 24, 48, 72 h.
Fig 5B: Repeated TRAIL vs Alternated TRAIL / TBQ, at 0, 24, 48, 72, 96 h.
"""

# %%
# read data for fitting and/or testing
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

# lookup tables with the collected data (data) and the treatment given each day (SCHEDULES);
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
# ============================================
# Our Model
# ============================================

"""
Growth g comes from the authors' fit to untreated dishes (Hill curve with n = 0.001,
so logistic with g = 24 * beta0 / (beta0 + 1) per day)
"""

# %%
g_fig1 = 24 * 0.0733260495398195 / (0.0733260495398195 + 1)# uses beta0 parameters from the authors' own fit
g_fig5B = 24 * 0.06488906250000012 / (0.06488906250000012 + 1)

# uses two kill rates, one per drug, each fitted to the individual drug regimens imported above
def dydt_cancer(t, y, g, kA, kN, aAN, aNA, aAT, aTA, aNT, aTN):
    A, N, T, D = y
    space = 1 - (A + N + T)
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
        # LSODA (Livermore Solver for Ordinary Differential Equations with Automatic method switching)
        # alternates between stiff and non-stiff integration methods.
        # Our ODEs may be stiff due to a mix of potentially large and small parameters.
        solved = ode.solve_ivp(dydt_cancer, (day, day + 1), y, t_eval=t_eval, method="LSODA",
                               args=(parameters["g"], kA, kN, parameters["aAN"], parameters["aNA"],
                                     parameters["aAT"], parameters["aTA"], parameters["aNT"], parameters["aTN"]))
        times.append(solved.t)
        states.append(solved.y)
        y = solved.y[:, -1]    # end of today is the start of tomorrow
    return np.concatenate(times), np.hstack(states)

# shades the plot according to the administered drug
def shade_drugs(ax, schedule):
    colors = {"TRAIL": "tab:blue", "TBQ": "tab:orange"}
    for day, drug in enumerate(schedule):
        if drug in colors:
            ax.axvspan(day, day + 1, color=colors[drug], alpha=0.1, lw=0)   # shades the entire day of administration

# cost is the sum of squared residuals (SSR). The fits find the parameters that minimize it
def cost(x, residuals):
    return np.sum(residuals(x) ** 2)

RATE_NAMES = ["aAN", "aNA", "aAT", "aTA", "aNT", "aTN"]
state_colors = ["tab:blue", "tab:orange", "tab:red", "tab:gray"]
state_labels = ["A", "N", "T", "Dead"] #Standardizes colors

# %%
# ============================================
# The Peyre et al. Model
# ============================================

"""
Calls the authors' models.py, solvers.py.
Their model has no dead state, so we add up what each kill removes.
"""

# %%
# finds the authors' models and solvers in the above path
sys.path.insert(0, str(PROJECT))
from simulation import models, solvers

#their final fitted values from the TRAIL (A) model and the TBQ (N) model, plus their growth fits
vA = pd.read_excel(PROJECT / "Model_3_A.xlsx", index_col=0)["final_value"]
vN = pd.read_excel(PROJECT / "Model_2_N.xlsx", index_col=0)["final_value"]
hill = pd.read_excel(PROJECT / "beta_0_parameters_for_Hill_proliferation.xlsx", index_col=0)

#picks right model based on spreadsheet 
def their_function(name):
    if "activation" in str(name):
        return models.parameter_activation
    if "inhibition" in str(name):
        return models.parameter_inhibition
    return models.parameter_constant

rep, alt = fig5b["Rep"].to_numpy(), fig5b["Alt"].to_numpy()   #% of dish, as their code uses

# everything their solver needs (same as Figure 6)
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

#drug (and instant kill) times on their clock, in hours
AUTHOR_TIMES = {"Repeated": {"TRAIL": [1, 25, 49, 73], "TBQ": []},
                "Alternated": {"TRAIL": [1, 49], "TBQ": [25, 73]}}

# Returns time (days) and A, N, T, D (fraction of dish), from day 1 as in their Fig 6
def run_authors(reg):
 # run their model for 74 h; at each time in time_death the targeted state is set to 0 (their instant kill)
    tm = AUTHOR_TIMES[reg] 
    sol, pieces = solvers.solve_model_with_2_drugs(0, 74, time_death_TRAIL=tm["TRAIL"], time_death_TBQ=tm["TBQ"],
                                                    TRAIL_input_time=tm["TRAIL"], TBQ_input_time=tm["TBQ"], print_=False, **authors_args)
    killed = {} #computes dead state
    for piece in pieces.values():
        t_kill = piece["time"][1]
        before = piece["sol"].iloc[-1]   # just before the kill
        killed[t_kill] = 0.0
        if t_kill in tm["TRAIL"]:
            killed[t_kill] += before["S_TRAIL"]
        if t_kill in tm["TBQ"]:
            killed[t_kill] += before["S_TBQ"]
         # keep from their t = 1 h (the first kill) on, and convert % of dish to fractions
    t_h = sol["Time"].to_numpy()
    keep = t_h >= 1
    D = [sum(v for tk, v in killed.items() if tk <= th) for th in t_h[keep]]
    y = np.array([sol["S_TRAIL"].to_numpy()[keep], sol["S_TBQ"].to_numpy()[keep], sol["T"].to_numpy()[keep], D]) / 100
    return (t_h[keep] + 23) / 24, y   # converts their t to 24 hrs

authors_curves = {reg: run_authors(reg) for reg in REGIMENS_5B}  #their A, N, T, D for both Fig 5B schedules

def at_hours(t, y, hours): #States (% of dish) at each hour;
    """States (% of dish) at each hour; at whole days, the last value (their post-kill state)."""
    out = []
    for h in hours:
        same = np.where(np.isclose(t, h / 24))[0]
        out.append(y[:, same[-1]] if len(same) > 0 else [np.interp(h / 24, t, y[k]) for k in range(len(y))])
    return 100 * np.array(out)

DAYS = np.array([24, 48, 72, 96])
HOURS = np.arange(24, 97)

#finds RMSE values
def living_rmse_vs_data(curves):
    """RMSE of living cells (A + N + T) against the 8 measured Fig 5B points: Repeated, Alternated, both."""
    gaps = [at_hours(*curves[reg], DAYS)[:, :3].sum(axis=1) - 100 * data[("5B", reg)][1:] for reg in REGIMENS_5B]
    return [np.sqrt(np.mean(gaps[0] ** 2)), np.sqrt(np.mean(gaps[1] ** 2)), np.sqrt(np.mean(np.concatenate(gaps) ** 2))]

rmse_peyre = living_rmse_vs_data(authors_curves)
print("Peyre et al. model vs Fig 5B data, RMSE (Repeated, Alternated, both):", np.round(rmse_peyre, 2))

def states_rmse_table(P, kA, kN, y0):
    gaps = {}
    for reg in REGIMENS_5B:
        t, y = run_cancer(SCHEDULES[("5B", reg)], P, y0, kA, kN)
        gaps[reg] = at_hours(t, y[:3], HOURS) - at_hours(*authors_curves[reg], HOURS)[:, :3]
    table = pd.DataFrame(index=["A", "N", "T", "Total"], columns=["Repeated", "Alternated", "Both"], dtype=float)
    for k, s in enumerate(["A", "N", "T", "Total"]):
        cols = slice(0, 3) if s == "Total" else k
        for reg in REGIMENS_5B:
            table.loc[s, reg] = np.sqrt(np.mean(gaps[reg][:, cols] ** 2))
        table.loc[s, "Both"] = np.sqrt(np.mean(np.concatenate([gaps[reg][:, cols].ravel() for reg in REGIMENS_5B]) ** 2))
    return table

#All four states, ours (solid) against the authors' (dotted)
def plot_states(P, kA, kN, y0, title, filename):
    """All four states, ours (solid) against the authors' (dotted)."""
    fig, axes = plt.subplots(figsize=(13, 5), ncols=2, sharey=True)
    for c, reg in enumerate(REGIMENS_5B):
        shade_drugs(axes[c], SCHEDULES[("5B", reg)])
        t, y = run_cancer(SCHEDULES[("5B", reg)], P, y0, kA, kN)
        ta, ya = authors_curves[reg]
        for k in range(4):
            axes[c].plot(t, y[k], color=state_colors[k], lw=2, label=f"{state_labels[k]} (our model)")
            axes[c].plot(ta, ya[k], color=state_colors[k], ls=":", label=f"{state_labels[k]} (Peyre et al.)")
        axes[c].set_yscale("symlog", linthresh=0.001)
        axes[c].set_ylim(0, 0.6)
        axes[c].set_xlabel("Time (days)")
        axes[c].set_title(f"Fig 5B: {reg}{title}")
    axes[0].set_ylabel("Cells (fraction of dish area)")
    axes[1].legend(bbox_to_anchor=(1.02, 0.5), loc="center left")
    sns.despine()
    plt.tight_layout()
    plt.savefig(filename, bbox_inches="tight")
    plt.show()

# %%
# ============================================
# Q1: Fit Our Model to the Authors' Predicted States
# ============================================

# %%

%authors' starting numbers
X0, pA, pN = authors_args["X0"] / 100, authors_args["S0_TRAIL_prop"], authors_args["S0_TBQ_prop"]
y0_authors = [X0 * pA, X0 * pN, X0 * (1 - pA - pN), 0.0]   # 29.07 %, 2.32 %, 1.45 % of the dish
targets = {}
for reg in ["Repeated", "Alternated"]:
    t, y = authors_curves[reg] # their time (days) and their A, N, T, D curves
    table = at_hours(t, y, HOURS) # their values every hour from 24 h to 96 h, in % of dish
    targets[reg] = table[:, :3] # keep columns A, N, T; drop D (were not fitting to D, it's computed)
 
def from_x(x): #labels numbers that the optimizer is testing at a given moment, handed to the model
    P = {"g": g_fig5B, #growth fixed at the Fig 5B value, based on authors' growth curve experiment
         "aAN": x[0], "aNA": x[1], # A <-> N
         "aAT": x[2], "aTA": x[3], # A <-> T
         "aNT": x[4], "aTN": x[5]} # N <-> T
    kA, kN = x[6], x[7] # TRAIL kill and TBQ kill
    return P, kA, kN

#residuals
def q1_residuals(x):
    P, kA, kN = from_x(x)
    res = []
    for reg in REGIMENS_5B:
        t, y = run_cancer(SCHEDULES[("5B", reg)], P, y0_authors, kA, kN)
        res.append((at_hours(t, y[:3], HOURS) - targets[reg]).ravel())
    return np.concatenate(res)

result = differential_evolution(
    cost, # number to minimize
    bounds=[(0, 10)] * 6 + [(0.1, KILL_CAP)] * 2,#allowed range for each of the 8 numbers
    args=(q1_residuals,), # residuals computed btwn our data and authors' fitted data
    seed=RANDOM_SEED
    maxiter=150, # stop after 150 rounds of guessing, at most
    popsize=10,# 10 guesses per round (10 x 8 = 80)
    tol=1e-8, # stop before 150 rounds if guesses stop improving past tolerance
    polish=True)
P_q1, kA_q1, kN_q1 = from_x(result.x)# label the best 8 numbers as rates and kills to be passed on to model

#prints rmse
rmse_q1 = states_rmse_table(P_q1, kA_q1, kN_q1, y0_authors)
print("Q1 RMSE against the authors' states (% of dish):")
print(rmse_q1.round(2))
plot_states(P_q1, kA_q1, kN_q1, y0_authors, ", whole-curve fit", "fig_q1_states.png")

# %%
# ============================================
# Q2: Fit Each Drug to Fig 1, Couple, Predict Fig 5B
# ============================================

"""
1. Fit each drug alone to Fig 1
2. Couple: A's outflow split between N and T by the TBQ balance as indicated by the singl-drug experiments
3. Start Fig 5B from its 0 h density only (the model does the splitting), and predict.
Unlike the author's model, here nothing is fitted on Fig 5B. It's used to test the predictions.
"""

#similar to our intiial model, except this time each drug's model is only able to capture kill rate, cells leaving the susceptible state, and cells entering it
# %%
def one_drug(x, drug):
    out, back, kill = x # out: sensitive -> T, back: T -> sensitive, kill: drug kill rate
    d0 = data[(drug, "Repeated")][0]   # measured density at 0 h (51.6 % of the dish)
    sens = back / (out + back) if out + back > 0 else 1.0 #sensitive cells are computed based on switching rates (i.e. cells that are not killed by drug are sensitive)
    P = {"g": g_fig1, "aAN": 0, "aNA": 0, "aAT": 0, "aTA": 0, "aNT": 0, "aTN": 0} #start rates, simplifying assumption
    if drug == "TRAIL":
        P["aAT"], P["aTA"] = out, back # TRAIL: only A <-> T
        return P, [sens * d0, 0.0, (1 - sens) * d0, 0.0], kill, 0  # start: A, N = 0, T, D = 0; kill goes to kA
    P["aNT"], P["aTN"] = out, back # TBQ: only N <-> T
    return P, [0.0, sens * d0, (1 - sens) * d0, 0.0], 0, kill  # start: A = 0, N, T, D = 0; kill goes to kN

#residual and rmse computation
def fig1_residuals(x, drug):
    P, y0, kA, kN = one_drug(x, drug)
    res = []
    for reg in REGIMENS_1:
        t, y = run_cancer(SCHEDULES[(drug, reg)], P, y0, kA, kN, steps=2)
        res.append(100 * (y[:3].sum(axis=0)[1::2] - data[(drug, reg)][1:]))   # living cells at 24, 48, 72 h
    return np.concatenate(res)

# fit each drug separately: then find parameters that minimize cost

fit1 = {}
for drug in ["TRAIL", "TBQ"]:
    result = differential_evolution(cost, bounds=[(0, 10), (0, 10), (0.1, KILL_CAP)], args=(lambda x, d=drug: fig1_residuals(x, d),),
                                    seed=RANDOM_SEED, maxiter=200, popsize=15, tol=1e-10, polish=True)
    fit1[drug] = result.x
    print(f"{drug} fit to Fig 1: out = {result.x[0]:.4f}, back = {result.x[1]:.4f}, kill = {result.x[2]:.1f} per day, "
          f"RMSE = {np.sqrt(np.sum(fig1_residuals(result.x, drug) ** 2) / 12):.2f}")

# %%
# Couple the two single-drug fits into one 4-state model
out_A, back_A, kA_q2 = fit1["TRAIL"] # TRAIL fit: A -> T, T -> A, TRAIL kill
out_N, back_N, kN_q2 = fit1["TBQ"] # TBQ fit: N -> T, T -> N, TBQ kill
fN = back_N / (back_N + out_N) #same as above
P_q2 = {"g": g_fig5B, # growth at the Fig 5B density, as above
        "aAN": out_A * fN,# cells leaving A go to N in the TBQ balance proportion...
        "aAT": out_A * (1 - fN),# ...and the rest go to T
        "aNA": back_A, "aTA": back_A,# N and T both return to A at the TRAIL fit's return rate
        "aNT": out_N, "aTN": back_N} # N <-> T  from the TBQ fit

# the mix of A, N, T where switching alone stops changing it (flows in = flows out for every state)
def drug_free_split(P):
    """Shares of A, N, T where switching alone stops changing them (Q^T share = 0, shares add to 1)."""
    Q = np.array([[-(P["aAN"] + P["aAT"]), P["aAN"], P["aAT"]],
                  [P["aNA"], -(P["aNA"] + P["aNT"]), P["aNT"]],
                  [P["aTA"], P["aTN"], -(P["aTA"] + P["aTN"])]])
    share = np.linalg.lstsq(np.vstack([Q.T, np.ones(3)]), np.array([0, 0, 0, 1.0]), rcond=None)[0]
    share = np.clip(share, 0, None) # remove small negative rounding errors
    return share / share.sum()

# Fig 5B start: only the 0 h density (32.8 %) is used, and the split is computed based on model's split
y0_q2 = list(data[("5B", "Repeated")][0] * drug_free_split(P_q2)) + [0.0] # A, N, T, D = 0
print("Q2 start (A, N, T, % of cells):", np.round(100 * drug_free_split(P_q2), 2))

rmse_q2 = states_rmse_table(P_q2, kA_q2, kN_q2, y0_q2)
print("Q2 RMSE against the authors' states (% of dish):")
print(rmse_q2.round(2))
plot_states(P_q2, kA_q2, kN_q2, y0_q2, "", "fig_q2_states.png")

# %%
# Living cells against the measured Fig 5B points
curves_q2 = {reg: run_cancer(SCHEDULES[("5B", reg)], P_q2, y0_q2, kA_q2, kN_q2, steps=97) for reg in REGIMENS_5B}
rmse_data = pd.DataFrame([living_rmse_vs_data(curves_q2), rmse_peyre], index=["Our model", "Peyre et al."],
                         columns=["Repeated", "Alternated", "Both"])
print("Living cells vs Fig 5B data, RMSE (% of dish):")
print(rmse_data.round(2))

fig, axes = plt.subplots(figsize=(13, 5), ncols=2, sharey=True)
for c, reg in enumerate(REGIMENS_5B):
    ax = axes[c]
    shade_drugs(ax, SCHEDULES[("5B", reg)])
    t, y = curves_q2[reg]
    ta, ya = authors_curves[reg]
    ax.plot(t, 100 * y[:3].sum(axis=0), color="black", lw=2, label="Our model (Q2 prediction)") # our A + N + T
    ax.plot(ta, 100 * ya[:3].sum(axis=0), ":", color="black", lw=2, label="Peyre et al. (model)") # their A + N + T
    ax.plot(np.arange(5), 100 * data[("5B", reg)], "ko", mfc="white", ms=8, zorder=5, label="Peyre et al. (data)")
    ax.set_title(f"Fig 5B: {reg}  (RMSE ours {rmse_data.loc['Our model', reg]:.2f}, Peyre {rmse_data.loc['Peyre et al.', reg]:.2f})")
    ax.set_xlabel("Time (days)")
axes[0].set_ylabel("Living cells, A + N + T (% of dish)")
axes[1].legend(bbox_to_anchor=(1.02, 0.5), loc="center left")
sns.despine()
plt.tight_layout()
plt.savefig("fig_q2_living_vs_fig5B.png", bbox_inches="tight")
plt.show()

# %%
# Parameters from each fit
parameters = pd.DataFrame({
    "Peyre et al.": ["0.92 x N share", "0.92 x T share", "19.3", "19.3", "0.036", "1.01", "instant", "instant"],
    "Q1 (fitted to authors' states)": [f"{P_q1[k]:.3f}" for k in ["aAN", "aAT", "aNA", "aTA", "aNT", "aTN"]] + [f"{kA_q1:.0f}", f"{kN_q1:.3f}"],
    "Q2 (fitted to single-drug data)": [f"{P_q2[k]:.3f}" for k in ["aAN", "aAT", "aNA", "aTA", "aNT", "aTN"]] + [f"{kA_q2:.0f}", f"{kN_q2:.0f}"],
}, index=["aAN", "aAT", "aNA", "aTA", "aNT", "aTN", "kA", "kN"])
print(parameters.to_string())
