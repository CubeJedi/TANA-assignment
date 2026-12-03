import numpy as np
from numpy.linalg import norm
import astropy
from astropy.units import Msun, pc, kpc, Mpc, km, s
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
    vr = np.sum(v_com*e_r, axis=1)
    Vr = e_r * np.full(e_r.T.shape, vr).T * vr.unit
    Vr_norm = np.abs(vr)
    # polar velocity
    vtheta = np.sum(v_com*e_theta, axis=1)
    Vtheta = e_theta * np.full(e_theta.T.shape, vtheta).T * vtheta.unit
    Vtheta_norm = np.abs(vtheta)
    # azimuthal velocity velocity
    vphi = np.sum(v_com*e_phi, axis=1)
    Vphi = e_phi * np.full(e_phi.T.shape, vphi).T * vphi.unit
    Vphi_norm = np.abs(vphi)
    # tangential velocity
    Vtan = Vtheta + Vphi
    vtan_norm = norm(Vtan, axis=1)
    if sim_info:
        return (v_com, v_bulk, v_com_norm), (Vr, Vr_norm), (Vphi, Vphi_norm), (Vtheta, Vtheta_norm), (Vtan, Vtan_norm)
    return (Vr, Vr_norm), (Vphi, Vphi_norm), (Vtheta, Vtheta_norm), (Vtan, Vtan_norm)


def cyl_velocities(coordinates, sim_info=False):
    v_xyz_sim = get_vel()
    v_bulk = np.mean(v_xyz_sim, axis=0)
    v_com = v_xyz_sim - v_bulk
    v_com_norm = norm(v_com, axis=1)
    _, (e_rho, e_phi, e_z) = TC(coordinates, unit_vecs=True)
    # radial component of velocity
    # and actual velocity vector in cartesian coordinates
    vrho = np.sum(v_com*e_rho, axis=1)
    Vrho = e_rho * np.full(e_rho.T.shape, vr).T * vrho.unit
    Vrho_norm = np.abs(vr)
    # z velocity
    vz = np.sum(v_com*e_z, axis=1)
    Vz = e_z * np.full(e_z.T.shape, vz).T * vz.unit
    Vz_norm = np.abs(vz)
    # azimuthal velocity velocity
    vphi = np.sum(v_com*e_phi, axis=1)
    Vphi = e_phi * np.full(e_phi.T.shape, vphi).T * vphi.unit
    Vphi_norm = np.abs(vphi)
    if sim_info:
        return (v_com, v_bulk, v_com_norm), (Vr, Vr_norm), (Vphi, Vphi_norm), (Vz, Vz_norm)
    return (Vr, Vr_norm), (Vphi, Vphi_norm), (Vz, Vz_norm)


def plot_rot_curve_sph(fit_params, coordinates, vtheta_sph=False, vphi_sph=False, vtan_sph=False, vphi_cyl=False):
    assert vtheta_sph + vphi_sph + vtan_sph + vphi_cyl < 2, 'too much scatter data to plot'
    pot_galpy = pspc(amp = fit_params[3]*Msun/pc**3,
                     alpha=fit_params[0],
                     r1=fit_params[1]*pc,
                     rc=fit_params[2]*pc
                    )
    R = np.linspace(0., 2e2, int(1e5)) * kpc
    v_circ = pot_galpy.vcirc(R)
    vc_mass = np.sqrt(G*basic.calc_mass(R)/R).to(km/s)

    # data velocities
    if vtheta_sph or vphi_sph or vtan_sph:
        _, (_, vphi), (_, vtheta), (_, vtan) = sph_velocities(coordinates)
        if vtheta_sph:
            vS = vtheta
        elif vphi_sph:
            vS = vphi
        else:
            vS = vtan
    elif vphi_cyl:
        _, (_, vphi), _ = cyl_velocities(coordinates)
        vS = vphi
    else:
        vS = False
    # plotting
        