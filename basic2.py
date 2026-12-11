import numpy as np
import h5py
from astropy.units import s, cm, Mpc, km, g, Msun

data = h5py.File('TNG50-1-Dark_subhalosCat.hdf5','r')

h = data['Header'].attrs["HubbleParam"]
objects = data['Subhalo']['SubhaloLen'][:]

def get_ul():
    return (data['Parameters'].attrs['UnitLength_in_cm'] * cm/h).to(Mpc)

def get_uv():
    return (data['Parameters'].attrs['UnitVelocity_in_cm_per_s']*cm/s/h).to(km/s)

def get_um():
    return (data['Parameters'].attrs['UnitMass_in_g'] * g/h).to(Msun)


def get_coordinates():
    return np.array([data['Subhalo']['SubhaloPos'][objects>80], data['Subhalo']['SubhaloCM']][objects>80]) * get_ul()

def get_vel():
    return data['Subhalo']['SubhaloVel'][objects>80] * get_uv()

def get_mass():
    return data['Subhalo']['SubhaloMass'][objects>80] * get_um()
def get_lbox():
    return data['Header'].attrs['BoxSize'] * get_ul()