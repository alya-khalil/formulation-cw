#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 15:10:14 2026

@author: alyakhalil
"""

import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams["font.size"] = 8

#Getting data from csv
df = pd.read_csv("/Users/alyakhalil/Downloads/SoF-Coursework-26-27-KineticData.csv")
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

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left")

ax1.grid(alpha=0.3)
fig.tight_layout()
plt.show()

#Fitting 

#hi
