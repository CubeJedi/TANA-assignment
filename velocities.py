import numpy as np
from numpy.linalg import norm
import astropy
from astropy.units import Msun, pc, kpc, Mpc, km, s, rad
from astropy.constants import G
import transform
from transform import spherical_units as SU
from transform import transform_cylindrical as TC
import basic
from basic import get_vel
import galpy
from galpy import potential
from galpy.potential import PowerSphericalPotentialwCutoff as pspc
import matplotlib
import matplotlib.pyplot as plt

def sph_velocities(coordinates, sim_info=False):
    v_xyz_sim = get_vel()
    v_bulk = np.mean(v_xyz_sim, axis=0)
    v_com = v_xyz_sim - v_bulk
    v_com_norm = norm(v_com, axis=1)
    e_r, e_theta, e_phi = SU(coordinates)
    # radial component of velocity
    # and actual velocity vector in cartesian coordinates
    vrdot = np.sum(v_com*e_r, axis=1)
    Vr = e_r * np.full(e_r.T.shape, vrdot).T * vrdot.unit
    Vr_norm = np.abs(vrdot)
    # polar velocity
    vthetadot = np.sum(v_com*e_theta, axis=1)
    Vtheta = e_theta * np.full(e_theta.T.shape, vthetadot).T * vthetadot.unit
    Vtheta_norm = np.abs(vthetadot)
    # azimuthal velocity velocity
    vphidot = np.sum(v_com*e_phi, axis=1)
    Vphi = e_phi * np.full(e_phi.T.shape, vphidot).T * vphidot.unit
    Vphi_norm = np.abs(vphidot)
    # tangential velocity
    Vtan = Vtheta + Vphi
    Vtan_norm = norm(Vtan, axis=1)
    if sim_info:
        return (v_com, v_bulk, v_com_norm), (Vr, vrdot, Vr_norm), (Vphi, vphidot, Vphi_norm), (Vtheta, vthetadot, Vtheta_norm), (Vtan, Vtan_norm)
    return (Vr, vrdot, Vr_norm), (Vphi, vphidot, Vphi_norm), (Vtheta, vthetadot, Vtheta_norm), (Vtan, Vtan_norm)


def cyl_velocities(coordinates, sim_info=False):
    v_xyz_sim = get_vel()
    v_bulk = np.mean(v_xyz_sim, axis=0)
    v_com = v_xyz_sim - v_bulk
    v_com_norm = norm(v_com, axis=1)
    _, (e_rho, e_phi, e_z) = TC(coordinates, unit_vecs=True)
    # radial component of velocity
    # and actual velocity vector in cartesian coordinates
    vrhodot = np.sum(v_com*e_rho, axis=1)
    Vrho = e_rho * np.full(e_rho.T.shape, vrhodot).T * vrhodot.unit
    Vrho_norm = np.abs(vrhodot)
    # z velocity
    vzdot = np.sum(v_com*e_z, axis=1)
    Vz = np.zeros(v_com.shape) * km/s
    Vz[:,2] = vzdot
    Vz_norm = np.abs(vzdot)
    # azimuthal velocity velocity
    vphidot = np.sum(v_com*e_phi, axis=1)
    Vphi = e_phi * np.full(e_phi.T.shape, vphidot).T * vphidot.unit
    Vphi_norm = np.abs(vphidot)
    if sim_info:
        return (v_com, v_bulk, v_com_norm), (Vrho, vrhodot, Vrho_norm), (Vphi, vphidot, Vphi_norm), (Vz, vzdot, Vz_norm)
    return (Vrho, vrhodot, Vrho_norm), (Vphi, vphidot, Vphi_norm), (Vz, vzdot, Vz_norm)


def where_bound(vr, vtan):
    phi_data = np.load('potentials_km.npy') * km**2/s**2
    necessary = (-2*phi_data - vr**2) >= 0
    bounded = vtan**2 <= (-2*phi_data - vr**2)
    fulfilled = necessary * bounded
    return fulfilled


def mean_tan(coordinates, vtan, nbins=50):
    A = np.zeros((len(coordinates), 2))
    r = norm(basic.com(coordinates), axis=1)
    A[:,0] += r.to_value(kpc)
    A[:,1] += vtan.to_value(km/s)
    # sort A
    q = np.argsort(r)
    A = A[q,:]
    # histogram
    counts, edges = np.histogram(A[:,0], bins=nbins)
    centers = 0.5 * (edges[1:] + edges[:-1]) * r.unit
    vtan_median = np.zeros(centers.shape)
    vtan_mean = np.zeros(centers.shape)
    ileft = 0
    iright = -1
    for i, count in enumerate(counts):
        iright += count
        vtan_median[i] += np.median(A[:,1][ileft:iright+1])
        vtan_mean[i] += np.mean(A[:,1][ileft:iright+1])
        ileft = iright + 1
    vtan_median = vtan_median * vtan.unit
    vtan_mean = vtan_mean * vtan.unit
    return centers, vtan_mean, vtan_median


def circv(ax_pot, R):
    vc = np.zeros(R.shape) * km/s
    for i, r in enumerate(R):
        vci = potential.vcirc(ax_pot, r)
        vc[i] += vci
    return vc


def plot_rot_curve(galpy_pot_sph,
                   coordinates,
                   galpy_pot_ax=False,
                   tlim=False,
                   tan=False, phi=False,
                   nbins=50,
                   Rres = 1e5,
                   savename=False
                  ):
    R = np.linspace(0., 2e2, int(Rres)) * kpc
    v_circ_sph = galpy_pot_sph.vcirc(R)
    vc_mass = np.sqrt(G*basic.calc_mass(R)/R).to(km/s)

    if galpy_pot_ax:
        v_circ_ax = circv(galpy_pot_ax, R).to(km/s)

    # data velocities  
    if tan:
        (_, _, vr), _, _, (_, vtan) = sph_velocities(coordinates)
        vS = vtan
        name = 'sph. tan'
    elif phi:
        _, (_, _,vphi), _ = cyl_velocities(coordinates)
        vS = vphi
        name = 'cyl. tan'
    else:
        vS = False * km/s
    # plotting
    plt.close()

    plt.plot(
        R,
        v_circ_sph,
        color='tab:blue',
        label=r'galpy circular velocity'
    )

    plt.plot(
        R,
        vc_mass,
        color='tab:orange',
        label=r'enclosed mass velocity'
    )

    if galpy_pot_ax:
        plt.plot(
            R,
            v_circ_ax,
            color='tab:red',
            label=r'galpy axial velocity'
        )

    if np.any(vS.value):
        r = norm(basic.com(coordinates), axis=1)
        plt.scatter(
            r,
            vS,
            color='black',
            marker='.',
            s=1,
            label=name
        )
        rtan, vtan_mean, vtan_median = mean_tan(coordinates, vS, nbins=nbins)
        plt.plot(
            rtan,
            vtan_mean,
            color='tab:green',
            label='mean'
        )
        plt.plot(
            rtan,
            vtan_median,
            color='tab:pink',
            label='median'
        )
    
    llim = 9e-2
    rlim = np.max(R).to_value(kpc)

    labelsize=18
    ticksize=14

    plt.xlim(left=llim, right=rlim)
    if tlim:
        plt.ylim(bottom=0., top=tlim)
    else:
        plt.ylim(bottom=0.)

    plt.xlabel(r'Radius $r$ (ckpc)', fontsize=labelsize)
    plt.ylabel(r'velocity $v$ $\left(\text{ckm}/\text{s}\right)$', fontsize=labelsize)

    plt.xticks(fontsize=ticksize)
    plt.yticks(fontsize=ticksize)

    plt.title(f'Rotation curves of the system', fontsize=labelsize)

    #plt.legend(fontsize=ticksize, loc='upper left', bbox_to_anchor=(1.04, 0.96))
    plt.legend(fontsize=ticksize)
    if savename:
        plt.savefig(f'images/rotcurves/{savename}.pdf', bbox_inches='tight')
    plt.show()