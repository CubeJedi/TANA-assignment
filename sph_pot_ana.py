import numpy as np
from numpy.linalg import norm
import basic
from astropy.units import km, s, kpc, pc, Msun
from astropy.constants import G
import matplotlib
import matplotlib.pyplot as plt
import galpy
from galpy import potential
from galpy.potential import PowerSphericalPotentialwCutoff as pspc
pos = basic.com(basic.get_coordinates())
mp = basic.get_mass()

def integral_sph_pot_analytical(r, positions=pos, particle_mass=mp):
    '''
    Calculates integral needed for the
    analytical expression of the spherical potential
    of a discrete number of point-particles

    Parameters
    ----------
    r (numpy.ndarray, astropy.units.quantity.Quantity): radii at which the integral
        is evaluated

    positions (numpy.ndarray, astropy.units.quantity.Quantity): center-of-mass coordinates
        of the particles.
            default value is `pos`, the center-of-mass
            coordinates of the 892678 cut-out

    particle_mass (float, astropy.units.quantity.Quantity): mass of the point-
        particles in the system. Function assumes that these are all the same.
            default value is `mp`, the particle mass of the 892678 cut-out

    Returns
    -------
    computed_int (numpy.ndarray, astropy.units.quantity.Quantity): evaluated integrals
    '''
    prefactor = G * particle_mass
    nop = len(positions)
    distances = np.sort(np.linalg.norm(positions, axis=1))
    mindist, maxdist = np.min(distances), np.max(distances)

    # Find the index immediately to the left of each radius
    # side="left" causes index q voor r=mindist to loop back to distmax
    # This only happens in the calculation of Iminmax
    # value of r=maxdist is never inserted in this function
    q = np.searchsorted(distances, r, side='right') - 1

    term1 = q / distances[q]
    term2 = -(nop - 1) / maxdist

    reciprocal_dists = 1 / distances
    #reverse the order cumsum and reverse back this way the i'th component from the last component to the i'th component
    suffix_sum = np.cumsum(reciprocal_dists[::-1])[::-1]
    #the last component should not be included and thus is substracted
    term3 = suffix_sum[q] - reciprocal_dists[-1]
    computed_int = prefactor * (term1 + term2 + term3)
    return computed_int


def calc_sph_pot_ana(r, positions=pos, particle_mass=mp):
    '''
    Analytically calculates the potential
    of a spherical system with a discrete
    number of point-particles

    Parameters
    ----------
    r (numpy.ndarray, astropy.units.quantity.Quantity): radii at which the potential
        is evaluated
        
    positions (numpy.ndarray, astropy.units.quantity.Quantity): center-of-mass coordinates
        of the particles.
            default value is `pos`, the center-of-mass
            coordinates of the 892678 cut-out

    particle_mass (float, astropy.units.quantity.Quantity): mass of the point-
        particles in the system. Function assumes that these are all the same.
            default value is `mp`, the particle mass of the 892678 cut-out

    Returns
    -------
    phi (numpy.ndarray, astropy.units.quantity.Quantity), 
    '''
    # needed constants
    Mtot = len(positions) * particle_mass
    distances = np.linalg.norm(positions, axis=1)
    mindist, maxdist = np.min(distances), np.max(distances)
    # General calculations
    Imono = (-G*Mtot/maxdist).to(km**2/s**2).value # from rmax to inf
    Iminmax = -integral_sph_pot_analytical(mindist).to(km**2/s**2).value #from rmin to rmax
    # First split up indices
    lindices = np.nonzero(np.where(r <= mindist, np.full(r.shape, 1.), np.zeros(r.shape)))[0]
    uindices = np.nonzero(np.where(maxdist <= r, np.full(r.shape, 1.), np.zeros(r.shape)))[0]
    filter1 = np.where(r < maxdist, np.full(r.shape, 1.), np.zeros(r.shape))
    filter2 = np.where(mindist < r, np.full(r.shape, 1.), np.zeros(r.shape))
    mindices = np.nonzero(filter1*filter2)[0]
    # Integrals for r<rmin and r> rmax are easy
    Ib = np.full(lindices.shape, Imono+Iminmax)
    Ie = np.full(uindices.shape, (-G*Mtot/(r[uindices])).to(km**2/s**2).value)
    # Everything in between
    Im = -integral_sph_pot_analytical(r[mindices]).to(km**2/s**2).value
    Im += Imono
    phi = np.concatenate((Ib, Im, Ie)) * km**2/s**2
    return phi


def plot_sph_pot(fit_params=False, savename=False):
    part_pot_radial = np.load('potentials_km.npy') * km**2/s**2
    r = norm(pos, axis=1).to(kpc)
    R = np.linspace(0., 2e4, int(2e6)) * kpc
    phi = calc_sph_pot_ana(R)

    labelsize=18
    ticksize=14
    
    plt.close()

    plt.scatter(
        r,
        part_pot_radial,
        color='black',
        marker='.',
        label='particles',
        s=1
    )

    plt.plot(
        R,
        phi,
        color='tab:blue',
        label='analytical'
    )

    if fit_params:
        pot_galpy = pspc(amp = fit_params[3],
                         alpha=fit_params[0],
                         r1=fit_params[1],
                         rc=fit_params[2]
                        )
        phi_galpy = pot_galpy(R, z=0)
        phi_galpy += (-np.max(phi_galpy)) + np.max(phi)
        plt.plot(
            R,
            phi_galpy,
            color='tab:orange',
            label='galpy fit'
        )
        

    llim = 9e-2
    rlim = np.max(R).to_value(kpc)
    plt.xlim(left=llim, right=rlim)
    plt.ylim(bottom=-4.1e4, top=0.)

    plt.xlabel(r'Radius $r$ (ckpc)', fontsize=labelsize)
    plt.ylabel(r'Potential $\Phi$ $\left(\text{ckm}^2/\text{s}^2\right)$', fontsize=labelsize)

    plt.xticks(fontsize=ticksize)
    plt.yticks(fontsize=ticksize)
    plt.ticklabel_format(axis='y', style='sci', scilimits=(4,4))

    plt.xscale('log')

    plt.title(f'Spherical potential of the system', fontsize=labelsize)

    plt.legend()
    if savename:
        plt.savefig(f'images/potential/{savename}.pdf', bbox_inches='tight')
    plt.show()