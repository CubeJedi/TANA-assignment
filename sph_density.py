import numpy as np
from numpy.linalg import norm
from astropy import units as u
from astropy.units import Msun, pc, kpc
from astropy.utils.masked import Masked
from basic import calc_dists, get_coordinates, get_mass
from math import ceil, floor
import matplotlib
import matplotlib.pyplot as plt

coords = get_coordinates()
mp = get_mass()

def calc_density(coordinates=coords, nbins=50, scale='linear', min_particles=5, m_particle=mp):
    '''
    Calculates the particle density in spherical bins

    Parameters
    ----------
    coordinates (numpy.ndarray, astropy.units.quantity.Quantity): center-of-mass coordinates
        of the particles.
            default value is `pos`, the center-of-mass
            coordinates of the 892678 cut-out

    nbins (int): number of bins in which to distribute the data

    scale (str): type of space used to create the bin-edges.
        If `linear`, then a linspace will be used.
        If `log` a geomspace will be used.
            default value is `linear`

    min_particles (int): minimum number of particles required in each valid bin.
        default value is 5

    m_particle (float, astropy.units.quantity.Quantity): mass of the point-
        particles in the system. Function assumes that these are all the same.
            default value is `mp`, the particle mass of the 892678 cut-out

    Returns
    -------
    rho (numpy.ma.MaskedArray): density in each bin in Msun/pc3

    rho_err (numpy.ma.MaskedArray): 1 sigma error
        on the density of each bin based on Poissonian statistics
        in Msun/pc3

    centers (numpy.ndarray, astropy.units.quantity.Quantity): radii
        corresponding to the centers of each bin
    '''
    if scale != 'linear' and scale != 'log':
        raise ValueError("scale must be 'linear' or 'log'")
    if type(coordinates) == u.quantity.Quantity and type(coordinates.value) != np.ndarray:
        raise TypeError("coordinates must be a numpy.ndarray")
    if type(coordinates) != u.quantity.Quantity and type(coordinates) != np.ndarray:
        raise TypeError("coordinates must be a numpy.ndarray")
    if len(coordinates) == 0:
        raise ValueError("coordinates cannot be empty.")
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("coordinates must have shape (N, 3).")
    if ceil(nbins) != floor(nbins) or nbins < 1:
        raise ValueError("nbins must be a strictly positive integer")
    if ceil(min_particles) != floor(min_particles) or min_particles < 1:
        raise ValueError("min_particles must be a strictly positive integer")
    r = calc_dists(coordinates)
    r = r[r > 0]
    bin_start = np.min(r)
    bin_end = np.nextafter(np.max(r), np.inf)
    if scale == 'linear':
        edges = np.linspace(bin_start, bin_end, nbins+1)
        centers = (edges[:-1] + edges[1:])/2
    else:
        edges = np.geomspace(bin_start, bin_end, nbins+1)
        centers = np.sqrt(edges[:-1] * edges[1:])
    counts, _ = np.histogram(r, bins=edges)
    mask = (counts < min_particles)
    counts = Masked(counts, mask=mask)
    Vshells = 4*np.pi/3 * (edges[1:]**3-edges[:-1]**3)
    rho = Masked(counts * (m_particle / Vshells), mask=mask)
    # estimate expectation value for Poissonian distribution
    # estimated expectation value is sampled density (or thus sampled counts)
    var_est = counts
    rho_err = (m_particle/Vshells) * np.sqrt(var_est)
    centers = centers
    return rho, rho_err, centers


def combine_data(coordinates, rswitch, nbins=50, min_particles=5, m_particle=mp):
    # rswitch is the radius at which it
    # switches from log to lin
    # nbins in each region
    # min_particles is min number of particles in each bin
    lin_rho, lin_rho_err, lin_centers = calc_density(
        coordinates=coordinates,
        nbins=nbins,
        scale='linear',
        min_particles=min_particles,
        m_particle=m_particle
    )

    log_rho, log_rho_err, log_centers = calc_density(
        coordinates=coordinates,
        nbins=nbins,
        scale='log',
        min_particles=min_particles,
        m_particle=m_particle
    )
    # indices of switch
    log_q = np.sum(np.where(log_centers < rswitch, 1, 0)) - 1
    lin_q = np.sum(np.where(lin_centers < rswitch, 1, 0)) - 1
    #
    tup_log_old = (log_rho, log_rho_err, log_centers)
    tup_log_new = []
    for a in tup_log_old:
        va = a[:log_q+1]
        va = va[~(log_rho.mask[:log_q+1])]
        tup_log_new.append(va)
    tup_log_new = tuple(tup_log_new)
    #
    tup_lin_old = (lin_rho, lin_rho_err, lin_centers)
    tup_lin_new = []
    for a in tup_lin_old:
        va = a[lin_q+1:]
        va = va[~(lin_rho.mask[lin_q+1:])]
        tup_lin_new.append(va)
    tup_lin_new = tuple(tup_lin_new)
    #
    rho = np.concatenate((tup_log_new[0], tup_lin_new[0]))
    rho_err = np.concatenate((tup_log_new[1], tup_lin_new[1]))
    centers = np.concatenate((tup_log_new[2], tup_lin_new[2]))
    return (centers, rho, rho_err)


def plot_dens_data(centers, density, sigma):
    plt.close()
    plt.errorbar(
        centers.to(kpc),
        density.to(Msun/pc**3),
        yerr=sigma.to(Msun/pc**3),
        fmt='o', ls='none',
        capsize=2,
        markersize=4,
        label='particle data'
    )
    
    llim = 5e-1
    rlim = 2e2
    
    plt.xlim(left=llim, right=rlim)
    plt.ylim(bottom=3e-8, top=2e-1)
    
    labelsize=18
    ticksize=14
    
    plt.xlabel(r'Radius $r$ (ckpc)', fontsize=labelsize)
    plt.ylabel(r'Density $\rho$ $\left(M_\odot/\text{pc}^3\right)$', fontsize=labelsize)
    
    plt.xticks(fontsize=ticksize)
    plt.yticks(fontsize=ticksize)
    
    plt.loglog()
    plt.grid()
    plt.show()