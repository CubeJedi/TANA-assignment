import numpy as np
from numpy.linalg import norm
import h5py
from astropy.units import s, cm, kpc, km, g, Msun

data = h5py.File('cutout_892678.hdf5','r')

h = data['Header'].attrs['HubbleParam']

def get_ul():
    'Imports the unit length in ckpc'
    return (data['Header'].attrs['UnitLength_in_cm']*cm/h).to(kpc)

def get_uv():
    'Imports the unit velocity in ckm/s'
    return (data['Header'].attrs['UnitVelocity_in_cm_per_s']*cm/s/h).to(km/s)

def get_um():
    'Imports the unit mass in Msun'
    return (data['Header'].attrs['UnitMass_in_g'] * g/h).to(Msun)


def get_coordinates():
    'Imports the simulation coordinates in kpc'
    return data['PartType1']['Coordinates'] * get_ul()

def get_vel():
    'Imports the simulation velocities in ckm/s'
    return data['PartType1']['Velocities'] * get_uv()

def get_mass():
    '''
    Imports particle mass in Msun

    Returns
    -------
    
    '''
    mass = (data['Header'].attrs['MassTable'] * get_um())[1]
    return (data['Header'].attrs['MassTable'] * get_um())[1]


def com(coordinates):
    '''
    Transforms the coordinates to the center-of-mass-frame

    Parameters
    ----------
    coordinates (numpy.ndarray): simulation coordinates of the particles

    Returns
    -------
    com_coords (numpy.ndarray): Coordinates in the center-of-mass-frame
    '''
    Rcom = np.sum(coordinates, axis=0)/coordinates.shape[0]
    com_coords = coordinates - Rcom
    return com_coords


def calc_dists(coordinates):
    '''
    Calculates the distances to each particle and sorts
    them from small to large

    Parameters
    ----------
    coordinates (numpy.ndarray): simulation coordinates of the particles

    Returns
    -------
    dists (numpy.ndarray): sorted distances to the particles
    '''
    dists = norm(com(coordinates), axis=1)
    dists = np.sort(dists)
    return dists


def calc_mass(r, coordinates=get_coordinates()):
    dists = calc_dists(coordinates)
    M_array = get_mass() * np.arange(1, len(dists)+1)
    q = np.searchsorted(dists, r, side='right') - 1
    M = M_array[q]
    M = np.where(r < np.min(dists), np.zeros(r.shape)*Msun, M)
    return M