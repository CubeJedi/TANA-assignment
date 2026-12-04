import numpy as np
import astropy
from astropy.units import pc, Msun, kpc
import astropy.utils.masked
from astropy.utils.masked import Masked
from numpy.linalg import norm
from scipy.optimize import curve_fit as fit
import pickle
import matplotlib
import matplotlib.pyplot as plt
import basic


def power_law_exp_ax(X, eps, alpha, b, c, amp_rho):
    R, z = X
    rn = np.sqrt(R**2 + eps**2*z**2)
    dens = amp_rho * (b/rn)**alpha * np.exp(- (r/c)**2)
    return dens


name = 'power-law-exp'

eps_min, eps_max = 1e-2, 1e2
alpha_min, alpha_max = 1e-4, 1e4
b_min, b_max = 1e1, 3e5 # in pc
c_min, c_max = 1e1, 3e5 # in pc
amp_rho_min, amp_rho_max = 0., np.inf

eps_guess = 0.9
alpha_guess = 2.6
b_guess = 2e3
c_guess = (80.*kpc).to_value(pc)
amp_rho_guess = 1e-1

bounds = (
    [eps_min, alpha_min, b_min, c_min, amp_rho_min],
    [eps_max, alpha_max, b_max, c_max, amp_rho_max]
)

guess = (eps_guess, alpha_guess, b_guess, c_guess, amp_rho_guess)

pnames = ('eps', 'alpha', 'b', 'c', 'rho')


def opt_fit(xdata, ydata, sigma):
    chi_list = []
    if type(ydata) == astropy.utils.masked.core.MaskedQuantity:
        Ydata = ydata[~ydata.mask]
        Sigma = sigma[~ydata.mask]
        Xdata = xdata[~ydata.mask]
    else:
        Ydata = ydata.copy()
        Sigma = sigma.copy()
        Xdata = xdata.copy()
    lbounds, ubounds = bounds[0], bounds[1]
    function = power_law_exp_ax
    b_index = 2
    interval = np.linspace(lbounds[b_index]+1e-3, ubounds[b_index]-1e-3, 2000, endpoint=False)
    for i, b in enumerate(interval):
        iguess = list(guess)
        iguess[b_index] = b
        iguess = tuple(iguess)
        ipopt, _ = fit(
            function,
            Xdata.to_value(pc),
            Ydata.to_value(Msun/pc**3),
            sigma=Sigma.to_value(Msun/pc**3),
            p0=iguess,
            bounds=pbounds,
            method='trf',
            maxfev=500000
        )
        iobs = function(Xdata, *ipopt)
        ichi2 = np.sum(((Ydata-iobs)/Sigma)**2)
        chi_list.append(ichi2)
    # now find the best value for b
    chi_list = np.array(chi_list)
    chi2 = np.min(chi_list)
    q = np.argmin(chi_list)
    fguess = list(guess)
    fguess[b_index] = interval[q]
    fguess = tuple(fguess)
    fpopt, fcov = fit(
            function,
            Xdata.to_value(pc),
            Ydata.to_value(Msun/pc**3),
            sigma=Sigma.to_value(Msun/pc**3),
            p0=fguess,
            bounds=pbounds,
            method='trf',
            maxfev=500000
        )
    return (fpopt, fcov, chi2)


def calc_density_cylinder(ax_coordinates, nbins=50, scale='linear', min_particles=50, m_particle=basic.get_mass()):
    # nbins in each direction
    rho = ax_coordinates[0]
    z = ax_coordinates[2]
    rho_bin_start = np.min(rho)
    rho_bin_end = np.nextafter(np.max(rho), np.inf)
    z_bin_start = np.min(z)
    z_bin_end = np.nextafter(np.max(z), np.inf)
    if scale == 'linear':
        rho_edges = np.linspace(rho_bin_start, rho_bin_end, nbins+1)
        rho_centers = (rho_edges[:-1] + rho_edges[1:])/2
        z_edges = np.linspace(z_bin_start, z_bin_end, nbins+1)
        z_centers = (z_edges[:-1] + z_edges[1:])/2
    elif scale == 'log':
        rho_edges = np.geomspace(rho_bin_start, rho_bin_end, nbins+1)
        rho_centers = np.sqrt(rho_edges[:-1] * rho_edges[1:])
        z_edges = np.geomspace(z_bin_start, z_bin_end, nbins+1)
        z_centers = np.sqrt(z_edges[:-1] * z_edges[1:])/2
    else:
        raise ValueError('Scale can only be log or linear')
    counts, _, _ = np.histogram2d(rho, z, bins=(rho_edges, z_edges))
    is_valid = (counts >= min_particles)
    V_shells = np.pi * np.einsum('i,j->ij',(z_edges[1:] - z_edges[:-1]), (rho_edges[1:]**2 - rho_edges[:-1]**2))
    # calculate density
    dens = counts * m_particle / V_shells
    dens = dens[is_valid]
    centers_ij = np.zeros((nbins, nbins, 2))
    for i, rho_c in enumerate(rho_centers):
        for j, z_c in enumerate(z_centers):
            centers_ij[i, j, :] += np.array([i, j])
    centers_ij = centers_ij[is_valid]
    # estimate expectation value for Poissonian distribution
    # estimated expectation value is sampled density (or thus sampled counts)
    var_est = counts[is_valid]
    dens_err = m_particle * np.sqrt(var_est) / V_shells[is_valid]
    rho_centers_valid = rho_centers[centers_ij[:,0].astype(int)]
    z_centers_valid = z_centers[centers_ij[:,1].astype(int)]
    return dens, dens_err, (centers_ij, rho_centers_valid, z_centers_valid)