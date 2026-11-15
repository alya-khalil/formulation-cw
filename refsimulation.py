#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov  4 22:37:55 2026

@author: alyakhalil
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, quad
from kinetics import k1, k2, A, B

#Initial operating conditions
init_conc = 8            #g kg^-1
temp = 15                #°C

#Seed parameters
avg_length = 100         #µm
stdv_length = 10         #µm
seed_mass = 1            #g

#Particle properties
cryst_rho = 1.11e-12     #g µm^-3
shape_factor = np.pi/4 

#Numerical parameters
max_length = 500         #µm
bin_length = 1           #µm
sim_time = 100        #s

#Reference run - solid phase

#Bins
L_edges = np.arange(0, max_length + bin_length, bin_length)
L = 0.5*(L_edges[:-1]+ L_edges[1:])
n_bins = len(L)

#Normal distribution curve
N = 1/(stdv_length*np.sqrt(2*np.pi))*np.exp(-0.5*((L-avg_length)/stdv_length)**2) 

#Mass per crystal in each bin
cryst_mass = cryst_rho*shape_factor*L**3

#Scale so total mass = 1g
N = N*seed_mass / np.sum(N*cryst_mass)   #N is the number of crystals in each bin

#Plotting PSD at t=0
plt.plot(L, N)
plt.xlabel("Length, L [µm]")
plt.ylabel("Crystals per bin [-]")
plt.show()

#Crystals per µm, f0 is initial seed distribution
dL = bin_length
f0 = N / dL

#adding liquid phase parameters
a = 3.37        #g/kg
b = 0.0359      #/C
eq_conc = a*np.exp(b*temp)      #g/kg

#Defining function     
def pbe_solid(t, y):      #edit - adding liquid phase calcs into this function because of recursion
    f = y[:n_bins]
    c = y[-1]

    S = c/eq_conc

    J = A * np.exp(-B / (np.log(S) ** 2))
    G = k1 * (S - 1) ** k2      #as S approaches 1, G starts to return NaN (not a number)
    G_valid = np.nan_to_num(G, nan=0.0)  # Replace NaN with 0.0

    F = np.zeros(n_bins + 1)
    F[0] = J
    F[1:] = G_valid*f
    df_dt = (F[:-1] - F[1:]) / dL   

    dm3_dt = np.sum(L ** 3 * df_dt * dL)

    dc_dt = -cryst_rho * shape_factor * dm3_dt
    return np.r_[df_dt, dc_dt]

#Solving 
'''
J_in = 0.0                    #J set to 0 for now
G = 1.0                       #G made up constant for now
t_end = 100                  
t_snap = [0, 25, 50, 100]
'''

y0 = np.r_[f0, init_conc]
t_eval = np.linspace(0, sim_time, 1000)

sol = solve_ivp(pbe_solid, [0, sim_time], y0, t_eval=t_eval)
f_sol = sol.y[:n_bins, :]
c_sol = sol.y[-1, :]

plt.plot(sol.t, c_sol)
plt.ylim(bottom = 0)
plt.xlabel("Time [s]")
plt.ylabel("Concentration [g/kg]")
plt.show()


#Plotting PSD at each timestamp 
for i, t in enumerate(sol.t):
    max_diff = np.max(f_sol[:,0]) - np.max(f_sol[:,-1])
    #if i % 100 == 0 or i == 0 or i == len(sol.t) - 1:           #plots at regular time intervals
    if (np.max(f_sol[:, 0]) - np.max(f_sol[:,i])) % (max_diff / 5) < 100 or i == 0 or i == len(sol.t) - 1:      #plots at regular intervals of max f value
        plt.plot(L, f_sol[:,i], label=f"t={t:.0f}s")
plt.xlabel("Length, L[µm]")
plt.ylabel("f [µm$^{-1}$]") 
plt.legend()
plt.show()

