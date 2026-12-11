import numpy as np
from math import floor, ceil
import astropy
from astropy.units import km, s, kpc, pc, Mpc, Msun
import matplotlib as mpl
import matplotlib.pyplot as plt
from galpy import potential
import ax_model as AM
from ax_model import power_law_exp_ax as plea


def round_log(a):
    if type(a) == astropy.units.quantity.Quantity:
        base = floor(np.log10(a.value))
        mag = floor(a.value/10**base) * a.unit
        res = (a.value % 10**base) // 10**(base-1) * a.unit
        return base, mag, res
    base = floor(np.log10(a))
    mag = floor(a/10**base)
    res = (a % 10**base) // 10**(base-1)
    return base, mag, res


def plot_pot(
    ax_pot,
    ax_coordinates,
    Rmax=140*kpc,
    zmax=110*kpc,
    Rmin=1e-1*kpc,
    zmin=1e-1*kpc,
    labelsize=18,
    ticksize=14,
    savename=False,
    contourlabels=False
):
    assert type(Rmax) == astropy.units.quantity.Quantity, 'Rmax must be a unit'
    assert type(Rmin) == astropy.units.quantity.Quantity, 'Rmin must be a unit'
    assert type(zmax) == astropy.units.quantity.Quantity, 'zmax must be a unit'
    assert type(zmin) == astropy.units.quantity.Quantity, 'zmin must be a unit'
    # start by gathering the particle data
    partR, partz = ax_coordinates[0], ax_coordinates[2]
    partPsi = (- np.load('potentials_km.npy') * km**2/s**2).value

    # we want neatly round off boundaries for calculations
    Rmax_base, Rmax_mag, Rmax_res = round_log(Rmax)
    newRmax = Rmax_mag*10**Rmax_base + (Rmax_res+1*Rmax.unit)*10**(Rmax_base-1)
    zmax_base, zmax_mag, zmax_res = round_log(zmax)
    newzmax = zmax_mag*10**zmax_base + (zmax_res+1*zmax.unit)*10**(zmax_base-1)

    Rmin_base, Rmin_mag, Rmin_res = round_log(Rmin)
    newRmin = Rmin_mag*10**Rmin_base + (Rmin_res-1*Rmin.unit)*10**(Rmin_base-1)
    zmin_base, zmin_mag, zmin_res = round_log(zmin)
    newzmin = zmin_mag*10**zmin_base + (zmin_res-1*zmin.unit)*10**(zmin_base-1)

    # calculate Psi in the model
    R = np.linspace(newRmin.to_value(Rmax.unit), newRmax.value, int(1e3)) * Rmax.unit
    z = np.linspace(newzmin.to_value(zmax), newzmax.value, int(1e3)) * zmax.unit
    RR, zz = np.meshgrid(R, z)
    Psi = - potential.evaluatePotentials(ax_pot, RR, zz).to_value(km**2/s**2)
    # for contours
    Psimin, Psimax = np.min(Psi), np.max(Psi)
    minbase, minmag, minres = round_log(Psimin)
    maxbase, maxmag, maxres = round_log(Psimax)
    minlim = minmag * 10**(minbase) + (minres+2)*10**(minbase-1)

    if maxres -2 <= 0:
        maxlim = maxmag * 10**(maxbase) + (10+maxres-2)*10**(maxbase-1)
    else:
        maxlim = maxmag*10**maxbase + (maxres-2)*10**(maxbase-1)
        
    equiPsi = np.geomspace(minlim, maxlim, 10)

    minv = minlim - 2*10**(minbase-1)
    maxv = maxlim + 2*10**(maxbase-1)
    

    # get rid of the annoying units
    partR = partR.to_value(Rmax.unit)
    partz = partz.to_value(zmax.unit)
    RR = RR.to_value(Rmax.unit)
    zz = zz.to_value(zmax.unit)

    # plotting
    plt.close()
    fig, ax = plt.subplots(figsize=(15, 7.5))
    
    contour = ax.contour(
        RR,
        zz,
        Psi,
        levels=equiPsi,
        colors='white',
        linewidths=0.7,
        norm=mpl.colors.LogNorm(vmin=minv, vmax=maxv),
    )

    if contourlabels:
        ax.clabel(contour, fontsize=labelsize)
    
    
    pmesh = ax.pcolormesh(
        RR,
        zz,
        Psi,
        norm=mpl.colors.LogNorm(vmin=minv, vmax=maxv),
        cmap='inferno',
    )
    
    
    
    plt.scatter(partR, partz,
                c=partPsi, cmap='inferno',
                vmin=minv, vmax=maxv, alpha=0.1,
                s=0.1
               )
    
    cbar = fig.colorbar(pmesh, ax=ax)
    cbar.set_label(r'$\Psi$ $(\text{ckm}^2/\text{s}^2)$', size=labelsize)
    
    cbar.ax.minorticks_on()
    
    cxmin, cxmax = cbar.ax.get_xlim()
    cbar.ax.hlines(equiPsi, cxmin, cxmax, colors='white', linewidth=1)
    cbar.ax.tick_params(labelsize=ticksize)

    xlabel = f'{r"$R$"} (c{Rmax.unit})'
    ylabel = f'{r"$z$"} (c{zmax.unit})'

    ax.set_xlabel(xlabel, fontsize=labelsize)
    ax.set_ylabel(ylabel, fontsize=labelsize)
    ax.set_title(r"Spheroidal potential of the system", fontsize=labelsize)
    ax.set_aspect("equal")
    ax.set_xlim(left=Rmin.to_value(Rmax.unit), right=Rmax.value)
    ax.set_ylim(bottom=zmin.to_value(zmax.unit), top=zmax.value)
    ax.tick_params(size=ticksize)
    if savename:
        plt.savefig(f'images/potential/{savename}.pdf')
    plt.show()


def plot_density(
    data,
    model_params,
    Rmax=140*kpc,
    zmax=110*kpc,
    Rmin=1e-1*kpc,
    zmin=1e-1*kpc,
    labelsize=18,
    ticksize=14,
    savename=False,
    dotsize=0.1,
    linewidth=0.5,
    contourlabels=False
):
    assert type(Rmax) == astropy.units.quantity.Quantity, 'Rmax must be a quantity'
    assert type(Rmin) == astropy.units.quantity.Quantity, 'Rmin must be a quantity'
    assert type(zmax) == astropy.units.quantity.Quantity, 'zmax must be a quantity'
    assert type(zmin) == astropy.units.quantity.Quantity, 'zmin must be a quantity'
    assert type(model_params[2]) == astropy.units.quantity.Quantity, 'c (model parameter) must be a quantity'
    assert type(model_params[3]) == astropy.units.quantity.Quantity, 'amp (model parameter) must be a quantity'
    # start by gathering the particle data
    partR, partz, partdens = data
    partdens = partdens.to_value(Msun/pc**3)

    # we want neatly round off boundaries for calculations
    Rmax_base, Rmax_mag, Rmax_res = round_log(Rmax)
    newRmax = Rmax_mag*10**Rmax_base + (Rmax_res+1*Rmax.unit)*10**(Rmax_base-1)
    zmax_base, zmax_mag, zmax_res = round_log(zmax)
    newzmax = zmax_mag*10**zmax_base + (zmax_res+1*zmax.unit)*10**(zmax_base-1)

    Rmin_base, Rmin_mag, Rmin_res = round_log(Rmin)
    newRmin = Rmin_mag*10**Rmin_base + (Rmin_res-1*Rmin.unit)*10**(Rmin_base-1)
    zmin_base, zmin_mag, zmin_res = round_log(zmin)
    newzmin = zmin_mag*10**zmin_base + (zmin_res-1*zmin.unit)*10**(zmin_base-1)

    # calculate density in the model
    R = np.linspace(newRmin.to_value(Rmax.unit), newRmax.value, int(1e3)) * Rmax.unit
    z = np.linspace(newzmin.to_value(zmax), newzmax.value, int(1e3)) * zmax.unit
    RR, zz = np.meshgrid(R, z)
    eps, alpha, c, amp = model_params
    density = plea((RR, zz), eps=eps, alpha=alpha, c=c, amp_rho=amp, quantities=True).to_value(Msun/pc**3)
    # for contours
    densmin, densmax = np.min(density), np.max(density)
    minbase, minmag, minres = round_log(densmin)
    maxbase, maxmag, maxres = round_log(densmax)
    minlim = minmag * 10**(minbase) + (minres+2)*10**(minbase-1)

    if maxres -2 <= 0:
        maxlim = maxmag * 10**(maxbase) + (10+maxres-2)*10**(maxbase-1)
    else:
        maxlim = maxmag*10**maxbase + (maxres-2)*10**(maxbase-1)

    minv = minlim - 2*10**(minbase-1)
    maxv = maxlim + 2*10**(maxbase-1)
    
    equidens = np.geomspace(minlim, maxlim, 10)
    

    # get rid of the annoying units
    partR = partR.to_value(Rmax.unit)
    partz = partz.to_value(zmax.unit)
    RR = RR.to_value(Rmax.unit)
    zz = zz.to_value(zmax.unit)

    # plotting
    plt.close()
    fig, ax = plt.subplots(figsize=(15, 7.5))
    
    contour = ax.contour(
        RR,
        zz,
        density,
        levels=equidens,
        colors='white',
        linewidths=0.7,
        norm=mpl.colors.LogNorm(vmin=minv, vmax=maxv),
    )

    if contourlabels:
        ax.clabel(contour, fontsize=labelsize)
    
    
    pmesh = ax.pcolormesh(
        RR,
        zz,
        density,
        norm=mpl.colors.LogNorm(vmin=minv, vmax=maxv),
        cmap='inferno',
    )
    
    
    plt.scatter(partR, partz,
                c=partdens, cmap='inferno',
                norm=mpl.colors.LogNorm(vmin=minv, vmax=maxv), alpha=1.0,
                s=dotsize, edgecolor='black', linewidth=linewidth
               )
    
    cbar = fig.colorbar(pmesh, ax=ax)
    cbar.set_label(r'$\rho$ $(M_\odot/\text{pc}^3)$', size=labelsize)
    
    cbar.ax.minorticks_on()
    
    cxmin, cxmax = cbar.ax.get_xlim()
    cbar.ax.hlines(equidens, cxmin, cxmax, colors='white', linewidth=1)
    cbar.ax.tick_params(labelsize=ticksize)

    xlabel = f'{r"$R$"} (c{Rmax.unit})'
    ylabel = f'{r"$z$"} (c{zmax.unit})'

    ax.set_xlabel(xlabel, fontsize=labelsize)
    ax.set_ylabel(ylabel, fontsize=labelsize)
    ax.set_title(r"Spheroidal density of the system", fontsize=labelsize)
    ax.set_aspect("equal")
    ax.set_xlim(left=Rmin.to_value(Rmax.unit), right=Rmax.value)
    ax.set_ylim(bottom=zmin.to_value(zmax.unit), top=zmax.value)
    ax.tick_params(size=ticksize)
    if savename:
        plt.savefig(f'images/density/{savename}.pdf')
    plt.show()


def plot_density_data(
    data,
    labelsize=18,
    ticksize=14,
    savename=False
):
    assert type(Rmax) == astropy.units.quantity.Quantity, 'Rmax must be a quantity'
    assert type(Rmin) == astropy.units.quantity.Quantity, 'Rmin must be a quantity'
    assert type(zmax) == astropy.units.quantity.Quantity, 'zmax must be a quantity'
    assert type(zmin) == astropy.units.quantity.Quantity, 'zmin must be a quantity'
    assert type(model_params[2]) == astropy.units.quantity.Quantity, 'c (model parameter) must be a quantity'
    assert type(model_params[3]) == astropy.units.quantity.Quantity, 'amp (model parameter) must be a quantity'
    # start by gathering the particle data
    partR, partz, partdens = data
    partdens = partdens.to_value(Msun/pc**3)
    Rmin, Rmax = np.min(partR), np.max(partR)
    zmin, zmax = np.min(partz), np.max(partz)

    # we want neatly round off boundaries for calculations
    Rmax_base, Rmax_mag, Rmax_res = round_log(Rmax)
    newRmax = Rmax_mag*10**Rmax_base + (Rmax_res+1*Rmax.unit)*10**(Rmax_base-1)
    zmax_base, zmax_mag, zmax_res = round_log(zmax)
    newzmax = zmax_mag*10**zmax_base + (zmax_res+1*zmax.unit)*10**(zmax_base-1)

    Rmin_base, Rmin_mag, Rmin_res = round_log(Rmin)
    newRmin = Rmin_mag*10**Rmin_base + (Rmin_res-1*Rmin.unit)*10**(Rmin_base-1)
    zmin_base, zmin_mag, zmin_res = round_log(zmin)
    newzmin = zmin_mag*10**zmin_base + (zmin_res-1*zmin.unit)*10**(zmin_base-1)
        

    # get rid of the annoying units
    partR = partR.to_value(Rmax.unit)
    partz = partz.to_value(zmax.unit)
    RR, zz = np.meshgrid(partR, partz)

    # plotting
    plt.close()
    fig, ax = plt.subplots(figsize=(15, 7.5))    
    
    
    mesh = ax.pcolormesh(partR, partz,
                c=partdens, cmap='inferno',
                norm=mpl.colors.LogNorm(vmin=10**minbase, vmax=10**(maxbase+1))
               )
    
    cbar = fig.colorbar(pmesh, ax=ax)
    cbar.set_label(r'$\rho$ $(M_\odot/\text{pc}^3)$', size=labelsize)
    
    cbar.ax.minorticks_on()
    
    cxmin, cxmax = cbar.ax.get_xlim()
    cbar.ax.hlines(equidens, cxmin, cxmax, colors='white', linewidth=1)
    cbar.ax.tick_params(labelsize=ticksize)

    xlabel = f'{r"$R$"} (c{Rmax.unit})'
    ylabel = f'{r"$z$"} (c{zmax.unit})'

    ax.set_xlabel(xlabel, fontsize=labelsize)
    ax.set_ylabel(ylabel, fontsize=labelsize)
    ax.set_title(r"Spheroidal density of the system", fontsize=labelsize)
    ax.set_aspect("equal")
    ax.set_xlim(left=Rmin.to_value(Rmax.unit), right=Rmax.value)
    ax.set_ylim(bottom=zmin.to_value(zmax.unit), top=zmax.value)
    ax.tick_params(size=ticksize)
    if savename:
        plt.savefig(f'images/density/{savename}.pdf')
    plt.show()