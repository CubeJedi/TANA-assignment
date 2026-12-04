import numpy as np
import h5py
from astropy.units import s, cm, Mpc, km, g, Msun

data = h5py.File('TNG100cat.hdf5', 'r')

h = data['Header'].attrs["HubbleParam"]
objects = data['Subhalo']['SubhaloLen'][:]

def get_ul():
    return (data['Parameters'].attrs['UnitLength_in_cm'] * cm/h).to(Mpc)

def get_uv():
    return (data['Parameters'].attrs['UnitVelocity_in_cm_per_s']*cm/s/h).to(km/s)

def get_um():
    return (data['Parameters'].attrs['UnitMass_in_g'] * g/h).to(Msun)


def get_coordinates_tng():
    return np.array([data['Subhalo']['SubhaloPos'][objects>80], data['Subhalo']['SubhaloCM'][objects>80]]) * get_ul()

def get_vel_tng():
    return data['Subhalo']['SubhaloVel'][objects>80] * get_uv()

def get_mass_tng():
    #first is total mass, second is baryon mass, third is stellar mass
    return data['Subhalo']['SubhaloMass'][objects>80] * get_um(), np.sum(np.delete(data['Subhalo']['SubhaloMassType'][objects>80], 1, axis=1) * get_um(), axis=1), data['Subhalo']['SubhaloMassType'][objects>80][:,4] * get_um()
def get_lbox_tng():
    return data['Header'].attrs['BoxSize'] * get_ul()