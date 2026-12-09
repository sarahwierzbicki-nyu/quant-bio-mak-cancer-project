# %%
import numpy as np
import scipy.integrate as ode
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec

# Set style and DPI for high-quality plots
plt.rcParams["figure.dpi"] = 300
# Uses the first font your computer has: Helvetica (Mac), Arial (Windows), or
# DejaVu Sans (ships with matplotlib, so Linux/WSL always has it)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
plt.rcParams["savefig.dpi"] = 300

# Increase font sizes for better readability
plt.rcParams["font.size"] = 12
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10
plt.rcParams["legend.fontsize"] = 10

# Use higher-quality lines and markers
plt.rcParams["lines.linewidth"] = 1.5
plt.rcParams["lines.markersize"] = 6

RANDOM_SEED = 47320218
#normal lab template

#mak equation 
#states (current populations)
# A - apoptosis-vulnerable
# N - necroptosis-vulnerable
# T - tolerant
# D - dead
def dydt_cancer(t, y, g, kA, kN, aAN, aNA, aAT, aTA, aNT, aTN):
   A, N, T, D = y
   space = 1 - (A + N + T)   # free space in the dish; cells can only grow if there's free space
   # g - cell growth rate
   # transitions
   # example - aAN - apoptosis to necroptosis
   # each a term means a cell changing from one state to another 
   dAdt = g * A * space - (aAN + aAT) * A + aNA * N + aTA * T - kA * A # g * A * space is the growth rate of each cell,
   dNdt = g * N * space - (aNA + aNT) * N + aAN * A + aTN * T - kN * N
   dTdt = g * T * space - (aTA + aTN) * T + aAT * A + aNT * N
   dDdt = kA * A + kN * N
   return dAdt, dNdt, dTdt, dDdt

#solve mak
def run_cancer(schedule, parameters, y0, kill=2.0, steps=25):
   times, states = [], []
   y = y0
   # time points as days in dish 
   for day, drug in enumerate(schedule):
      kA = kill if drug == "TRAIL" else 0
      kN = kill if drug == "TBQ" else 0
      t_eval = np.linspace(day, day + 1, steps)
      solved = ode.solve_ivp(dydt_cancer, (day, day + 1), y, t_eval=t_eval,
                             args=(parameters["g"], kA, kN,
                                   parameters["aAN"], parameters["aNA"],
                                   parameters["aAT"], parameters["aTA"],
                                   parameters["aNT"], parameters["aTN"]))
      times.append(solved.t)
      states.append(solved.y)
      y = solved.y[:, -1]    # end of today is the start of tomorrow
   return np.concatenate(times), np.hstack(states)

#plot
def plot_solved_cancer(t, y, ax):
   labels = ["Apoptosis-vulnerable", "Necroptosis-vulnerable", "Tolerant", "Dead"]
   colors = ["tab:blue", "tab:orange", "tab:red", "tab:gray"]
   for i in range(4):
      ax.plot(t, y[i], color=colors[i], label=labels[i])
      ax.scatter(t[::6], y[i][::6], color=colors[i], alpha=0.5, s=15)
   ax.set_xlabel("Time (days)")
   return ax

# illustrative values (per day), just made up numbers, not based on the data
parameters = {
   "g": 0.6,
   "aAN": 0.3, "aNA": 0.3,
   "aAT": 0.1, "aTA": 0.2,
   "aNT": 0.1, "aTN": 0.2,
}

# initial fractions of the dish: A, N, T, D; another random parameter 
y0 = (0.20, 0.10, 0.03, 0.0)

fig, axes = plt.subplots(figsize=(11, 4), ncols=2, sharey=True)

t, y_trail = run_cancer(["TRAIL"] * 4, parameters, y0)
plot_solved_cancer(t, y_trail, axes[0])
axes[0].set_title("Repeated TRAIL")
axes[0].set_ylabel("Cells (fraction of dish area)")

t, y_alt = run_cancer(["TRAIL", "TBQ"] * 2, parameters, y0)
plot_solved_cancer(t, y_alt, axes[1])
axes[1].set_title("Alternating TRAIL / TBQ")
axes[1].legend(bbox_to_anchor=(1.02, 0.6), loc="center left")

sns.despine()
plt.tight_layout()
plt.show()

print("Living cells, repeated TRAIL:", y_trail[:3, -1].sum().round(3))
print("Living cells, alternating:   ", y_alt[:3, -1].sum().round(3))
print("Dead, repeated / alternating:", y_trail[3, -1].round(3), y_alt[3, -1].round(3))