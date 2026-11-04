#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov  4 22:37:55 2026

@author: alyakhalil
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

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
sim_time = 86400         #s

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

#Defining function 
def pbe_solid(t, f):      
    F = np.zeros(n_bins + 1)
    F[0] = J_in
    F[1:] = G*f
    return (F[:-1] - F[1:]) / dL   

#Solving 
J_in = 0.0                    #J set to 0 for now
G = 1.0                       #G made up constant for now
t_end = 100                  
t_snap = [0, 25, 50, 100]

sol = solve_ivp(pbe_solid, [0, t_end], f0, t_eval=t_snap)

#Plotting PSD at each timestamp 
for i, t in enumerate(sol.t):
    plt.plot(L, sol.y[:,i], label=f"t={t:.0f}s")
plt.xlabel("Length, L[µm]")
plt.ylabel("f [µm$^{-1}$]") 
plt.legend()
plt.show()
