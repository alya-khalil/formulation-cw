#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov  4 22:37:55 2026

@author: alyakhalil
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.integrate import solve_ivp

#Initial operating conditions
init_conc = 8         #g kg^-1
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
bin_length = 1         #µm
sim_time = 86400       #s

#Reference run 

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

#Crystals per µm, f0 is initial seed distribution
dL = bin_length
f0 = N / dL

#fitted parameters from the kinetics data
k1 = 25.41390836073696
k2 = 1.3194922765155277
A = 139999741.16005206
B = 9.999998298123327

#adding liquid phase parameters
a = 3.37        #g/kg
b = 0.0359      #/C
eq_conc = a*np.exp(b*temp)      #g/kg

#Defining function     
def pbe(t, y):      #edit - adding liquid phase calcs into this function because of recursion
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

y0 = np.r_[f0, init_conc]
t_eval = np.r_[0, np.geomspace(1, sim_time, 1000)]

sol = solve_ivp(pbe, [0, sim_time], y0, t_eval=t_eval, rtol=1e-8, atol=1e-10)
f_sol = sol.y[:n_bins, :]
c_sol = sol.y[-1, :]

#Calculating process time
frac = (init_conc - c_sol) / (init_conc - c_sol[-1])
t_99 = sol.t[np.argmax(frac >= 0.99)]
print(f"99% complete at {t_99:.1f} s")

#Plotting PSD at each timestamp 
snap_fracs = [0, 0.05, 0.1, 0.25, 1.0]

for fr in snap_fracs:
    i = np.argmin(abs(sol.t - fr * t_99))
    plt.plot(L, f_sol[:, i], label=f"t={sol.t[i]:.0f}s")
plt.xlabel("Length, L[µm]")
plt.ylabel("f [µm$^{-1}$]") 
plt.title("A) Reference PBE evolution over time")
plt.legend()
plt.grid()

#Method of Moments Approximate Solution
def mom(t,y):
    m0, m1, m2, m3, c=y
    S = c / eq_conc
    
    J = A * np.exp(-B / (np.log(S) ** 2))
    G = k1 * (S - 1) ** k2
    G_valid = np.nan_to_num(G, nan=0.0)
    
    dm0_dt = J
    dm1_dt = 1 * G_valid * m0
    dm2_dt = 2 * G_valid * m1
    dm3_dt = 3 * G_valid * m2
    dc_dt = -cryst_rho * shape_factor * dm3_dt
    
    return [dm0_dt, dm1_dt, dm2_dt, dm3_dt, dc_dt]

m0_init = np.sum(f0 * dL)
m1_init = np.sum(L * f0 * dL)
m2_init = np.sum(L**2 * f0 * dL)
m3_init = np.sum(L**3 * f0 * dL)

y0_mom = [m0_init, m1_init, m2_init, m3_init, init_conc]

sol_mom = solve_ivp(mom, [0, sim_time], y0_mom, t_eval=t_eval, rtol=1e-8, atol=1e-10)
m0_mom, m1_mom, m2_mom, m3_mom, c_mom = sol_mom.y


#Moments of PBE solution
L_col = L.reshape(-1,1)

m0_pbe = np.sum(f_sol * dL, axis=0)
m1_pbe = np.sum(L_col * f_sol * dL, axis=0)
m2_pbe = np.sum(L_col**2 * f_sol * dL, axis=0)
m3_pbe = np.sum(L_col**3 * f_sol * dL, axis=0)


#Comparing MoM to PBE: average relative error and maximum error of individual moments over time 
moments_pbe = np.array([m0_pbe, m1_pbe, m2_pbe, m3_pbe])
moments_mom = np.array([m0_mom, m1_mom, m2_mom, m3_mom])

names = ["m0", "m1", "m2", "m3"]

errors = np.abs((moments_pbe - moments_mom) / moments_mom)*100

for i, name in enumerate(names):
    print(f"{name}: Average relative error = {np.mean(errors[i]):.2f}%")
    
c_error = np.abs((c_sol-c_mom) / c_mom) *100

print(f"Average concentration error: {np.mean(c_error):.2f}%")

for i, name in enumerate(names):
    print(f"{name}: Maximum relative error = {np.max(errors[i]):.2f}%")

print(f"Maximum concentration error: {np.max(c_error):.2f}%")

#sensetivity analysis for initial concentration and temperature
def time_sens(C0, T):

    eq_conc = a*np.exp(b*T)

    def conc_sens(t, y):
        f = y[:n_bins]
        c = y[-1]

        S = c/eq_conc

        J = A * np.exp(-B / (np.log(S) ** 2)) if S > 1 else 0
        G = k1 * (S - 1) ** k2 if S > 1 else 0
        G_valid = np.nan_to_num(G, nan=0.0)

        F = np.zeros(n_bins + 1)
        F[0] = J
        F[1:] = G_valid*f
        df_dt = (F[:-1] - F[1:]) / dL   

        dm3_dt = np.sum(L ** 3 * df_dt * dL)

        dc_dt = -cryst_rho * shape_factor * dm3_dt
        return dc_dt

    y0 = np.r_[f0, C0]
    t_eval = np.r_[0, np.geomspace(1, sim_time, 1000)]
    sol_sens = solve_ivp(conc_sens, [0, sim_time], y0, t_eval=t_eval)
    c_sol = sol_sens.y[-1,:]

    frac = (C0 - c_sol) / (C0 - c_sol[-1])
    t_99 = sol_sens.t[np.argmax(frac >= 0.99)]
    C_99 = c_sol[np.argmax(frac >= 0.99)]
    C_diff = C0 - C_99
    return C_diff/t_99

#function to compare final PBE with different initial conditions
def PBE_sens(C0_test, T_test):
    eq_conc = a*np.exp(b*T_test)

    def PBE_sens_func(t, y):
        f = y[:n_bins]
        c = y[-1]

        S = c/eq_conc

        J = A * np.exp(-B / (np.log(S) ** 2))
        G = k1 * (S - 1) ** k2
        G_valid = np.nan_to_num(G, nan=0.0)

        F = np.zeros(n_bins + 1)
        F[0] = J
        F[1:] = G_valid*f
        df_dt = (F[:-1] - F[1:]) / dL

        dm3_dt = np.sum(L ** 3 * df_dt * dL)
        dc_dt = -cryst_rho * shape_factor * dm3_dt

        return np.r_[df_dt, dc_dt]


    y0 = np.r_[f0, C0_test]
    sol_sens = solve_ivp(PBE_sens_func, (0, 86400), y0, t_eval=(0, 86400))
    return sol_sens



#plotting subplots on one figure
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
fig.subplots_adjust(wspace=0.01, hspace=0.01)

#Plotting m1 and m3 (PBE vs MoM) 
ax1 = ax[0,0]
ax2 = ax1.twinx()

ax1.plot(sol.t, m1_pbe, color="tab:blue", label="m1 PBE")
ax1.plot(sol_mom.t, m1_mom, "o", ms=3, color="tab:blue", markevery=10, label="m1 MoM")
ax1.set_xlabel("Time [s]")
ax1.set_ylabel("m$_1$ [# µm]", color="tab:blue")
ax1.tick_params(axis="y", labelcolor="tab:blue")


ax2.plot(sol.t, m3_pbe, color="tab:red", label="m3 PBE")
ax2.plot(sol_mom.t, m3_mom, "s", ms=3, color="tab:red", markevery=10, label="m3 MoM")
ax2.set_ylabel("m$_3$ [# µm$^3$]", color="tab:red")
ax2.tick_params(axis="y", labelcolor="tab:red")

ax1.set_xlim(0, 100)
ax1.grid(alpha=0.3)

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="best")

ax[0,0].set_title("A) Comparing first and third moments calculated using PBE and MoM")

#Plotting Concentration vs Time (PBE vs MoM) between time 0 and 100s 
ax[0,1].plot(sol.t, c_sol, label="PBE")
ax[0,1].plot(sol_mom.t, c_mom, "o", ms=3, color = 'red', markevery=10, label="MoM")
ax[0,1].axhline(y=eq_conc, color='grey', linestyle='--', label="Equilibrium Concentration, c* [g kg$^{-1}$]")

ax[0,1].set_xlim(0,100)
ax[0,1].set_ylim(5,8.2)
ax[0,1].set_xlabel("Time [s]")
ax[0,1].set_ylabel("Concentration [g kg$^{-1}$]")
ax[0,1].set_title("B) Comparing concentration vs time calculated using PBE and MoM")
ax[0,1].legend()
ax[0,1].grid()

#range of initial concentrations and temperatures for sensitivity analysis
T_range = np.linspace(11, 16, 20)
C0_range = np.linspace(7, 12, 20)

C0_grid, T_grid = np.meshgrid(C0_range, T_range)
time_grid = np.zeros_like(C0_grid)

for i in range(len(T_range)):
    for j in range(len(C0_range)):
        time_grid[i, j] = time_sens(C0_range[j], T_range[i])

#plotting contour plot of time to 99% completion as a function of initial concentration and temperature
contour = ax[1,0].contourf(C0_grid, T_grid, time_grid, levels=20, cmap='viridis')
cbar = fig.colorbar(contour, ax=ax[1,0])
cbar.set_label('Average crystal production rate [g kg$^{-1}$ s$^{-1}$]')
ax[1,0].set_xlabel('Initial Concentration [g kg$^{-1}$]')
ax[1,0].set_ylabel('Temperature [°C]')
ax[1,0].set_title('C) Sensitivity analysis: average production rate at time of 99% completion')

#range of initial conditions for comparison
C0_test_list = [10, 12]
T_test_list = [13, 11]

#plotting final PBE for each initial condition and comparing with reference case
ax[1,1].plot(L, f_sol[:, 0], color="#0BABEB", label=f"Reference run initial PBE")
ax[1,1].plot(L, f_sol[:, -1], color="#0E3979", label=f"Reference run final PBE")
for i, index in enumerate(C0_test_list):
    sol_sens = PBE_sens(C0_test_list[i],15)
    colour = cm.Greens((i+1)/3)
    ax[1,1].plot(L, sol_sens.y[:n_bins, 1], '--', color=colour, label=f"C0 = {C0_test_list[i]} g kg$^-$$^1$")
for i, index in enumerate(C0_test_list):
    sol_sens = PBE_sens(8, T_test_list[i])
    colour = cm.Reds((i+1)/3)
    ax[1,1].plot(L, sol_sens.y[:n_bins, 1], '--', color=colour, label=f"T = {T_test_list[i]}°C")
ax[1,1].set_xlabel("Length, L[µm]")
ax[1,1].set_ylabel("f [µm$^{-1}$]")
ax[1,1].set_title("D) Sensitivity analysis: comparing the final PBE with varying initial conditions")
ax[1,1].legend()
ax[1,1].grid()

plt.tight_layout(pad=0.1)
plt.show()