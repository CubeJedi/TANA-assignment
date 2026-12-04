import numpy as np
from numpy.linalg import norm
import basic
from basic import com
import astropy
from astropy.units import rad
import velocities


def spherical_units(coordinates):
    # assure coordinates are in com frame
    com_coordinates = com(coordinates)
    e_r = com_coordinates
    e_r /= np.full(e_r.T.shape, norm(com_coordinates, axis=1)).T * e_r.unit
    # projection of e_r onto the xy-plane
    e_r_xy = np.zeros(e_r.shape)
    e_r_xy[:,0] += e_r[:,0]
    e_r_xy[:,1] += e_r[:,1]
    e_phi = np.zeros(com_coordinates.shape)
    e_phi_3 = np.zeros(len(coordinates))
    e_phi_1 = -e_r_xy[:,1] / norm(e_r_xy, axis=1)
    e_phi_2 = e_r_xy[:,0] / norm(e_r_xy, axis=1)
    e_phi[:,0] += e_phi_1
    e_phi[:,1] += e_phi_2
    e_phi[:,2] += e_phi_3
    e_theta = np.cross(e_phi, e_r)
    return (e_r, e_theta, e_phi)


def transform_cylindrical(coordinates, unit_vecs=False):
    # assure coordinates are in com frame
    com_coordinates = com(coordinates)
    e_r = np.zeros(com_coordinates.shape)
    e_r = com_coordinates / (np.full(e_r.T.shape, norm(com_coordinates, axis=1)).T * com_coordinates.unit)
    # projection of e_r onto the xy-plane
    e_rho = np.zeros(e_r.shape)
    e_rho[:,0] += e_r[:,0]
    e_rho[:,1] += e_r[:,1]
    e_phi = np.zeros(com_coordinates.shape)
    e_phi_3 = np.zeros(len(coordinates))
    e_phi_1 = -e_rho[:,1] / norm(e_rho, axis=1)
    e_phi_2 = e_rho[:,0] / norm(e_rho, axis=1)
    e_phi[:,0] += e_phi_1
    e_phi[:,1] += e_phi_2
    e_phi[:,2] += e_phi_3
    # get phi
    phi = np.arccos(np.dot(e_rho, np.array([1, 0, 0]))) * rad
    e_z = np.array([0., 0., 1.])
    rho = np.sqrt(com_coordinates[:,0]**2 + com_coordinates[:,1]**2)
    z = com_coordinates[:,2]
    if unit_vecs:
        return (rho, phi, z), (e_rho, e_phi, e_z)
    return rho, phi, z


def transform_coordinates(coordinates, new_z_vec, unit_vec=False):
    # takes the original coordinates
    # and transforms them
    # new_z_vec is vector along the new_z_axis
    e_zn = new_z_vec / norm(new_z_vec)
    # the new e_x has two degrees of freedom
    # we say that it lays in the former xy-plane
    e_xn_3 = 0.
    e_xn_1 = np.sqrt((e_zn[1]**2)/ (e_zn[1]**2 + e_zn[0]**2))
    e_xn_2 = - e_zn[0] * e_xn_1 / e_zn[1]
    e_xn = np.array([e_xn_1, e_xn_2, e_xn_3])
    e_yn = np.cross(e_zn, e_xn)
    # now project the coordinates
    com_coordinates = com(coordinates)
    pos_new = np.zeros(com_coordinates.shape) * coordinates.unit
    pos_new[:,0] += np.dot(com_coordinates, e_xn)
    pos_new[:,1] += np.dot(com_coordinates, e_yn)
    pos_new[:,2] += np.dot(com_coordinates, e_zn)
    if unit_vec:
        return pos_new, (e_xn, e_yn, e_zn)
    return pos_new


def ang_mom(coordinates, total=False):
    rvec = com(coordinates)
    _, _, _, (vtan, _) = velocities.sph_velocities(coordinates)
    L = np.cross(rvec, vtan)
    Ltot = np.sum(L, axis=0)
    Ltotnorm = norm(Ltot)
    e_Ltot = Ltot/Ltotnorm
    Lnorm = norm(L, axis=1)
    e_L = np.zeros(L.shape)
    e_L[:,0] += (L[:,0] / Lnorm)
    e_L[:,1] += (L[:,1] / Lnorm)
    e_L[:,2] += (L[:,2] / Lnorm)
    if total:
        return Ltot, Ltotnorm, e_Ltot
    return e_L


def direction(vector):
    # project vector onto xy-plane
    w = np.array([
        vector[0],
        vector[1],
        0
    ])
    cost = norm(w)/norm(vector)
    theta = np.arccos(cost)
    if vector[2] < 0:
        theta = -theta
    cosp = w[0] / norm(w)
    phi = np.arccos(cosp)
    if w[1] < 0:
        phi = 2*np.pi - phi
    return phi, theta
    