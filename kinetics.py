#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 15:10:14 2026

@author: alyakhalil
"""

import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import numpy as np
plt.rcParams["font.size"] = 8

#edit - making the code read a shared version of kinetcis csv file instead of local version
project_dir = Path(__file__).resolve().parent
kinetics_file = project_dir / "data" / "SoF-Coursework-26-27-KineticData.csv"
df = pd.read_csv(kinetics_file)

'''
#Getting data from csv
df = pd.read_csv("/Users/alyakhalil/Downloads/SoF-Coursework-26-27-KineticData.csv")
'''
print(df)

S = df["Supersaturation [-]"]
G = df["Growth rate [μm s^{-1}]"]
J = df["Nucleation rate [s^{-1} kg^{-1}]"]


#Plotting Raw Kinetic Data
fig, ax1 = plt.subplots(figsize=(4, 3))

ax1.plot(S, G, "o", ms=3, mfc="none", mec="tab:blue", label="G (data)")
ax1.set_xlabel("Supersaturation, S [-]")
ax1.set_ylabel("Growth rate, G [μm s$^{-1}$]", color="tab:blue")
ax1.tick_params(axis="y", labelcolor="tab:blue")

ax2 = ax1.twinx()
ax2.plot(S, J, "s", ms=3, mfc="none", mec="tab:orange", label="J (data)")
ax2.set_ylabel("Nucleation rate, J [s$^{-1}$ kg$^{-1}$]", color="tab:orange")
ax2.tick_params(axis="y", labelcolor="tab:orange")

ax1.grid(alpha=0.3)
fig.tight_layout()

#Fitting 
def model_G(S, k1, k2):
    return k1 * ((S - 1) ** k2)
params_G, covariance_G = curve_fit(model_G, S, G)
k1, k2 = params_G
print("Fitted parameters for G: k1 =", k1, ", k2 =", k2)

def model_J(S, A, B):
    return A * np.exp(-B / (np.log(S) ** 2))
params_J, covariance_J = curve_fit(model_J, S, J)
A, B = params_J
print("Fitted parameters for J: A =", A, ", B =", B)

#plotting fitted models
S_fit = np.linspace(min(S) + 0.0001, max(S), 100)
G_fit = model_G(S_fit, k1, k2)
J_fit = model_J(S_fit, A, B)
ax1.plot(S_fit, G_fit, '--', label='G model', color='tab:blue')
ax2.plot(S_fit, J_fit, '--', label='J model', color='tab:orange')

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left")

plt.show()

#hi