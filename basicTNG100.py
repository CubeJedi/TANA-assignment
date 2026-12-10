import numpy as np
import h5py
from astropy.units import s, cm, Mpc, km, g, Msun, yr

data = h5py.File('TNG100cat.hdf5', 'r')

h = data['Header'].attrs["HubbleParam"]
subhalo_flag = data["Subhalo"]["SubhaloFlag"][:].astype(bool) #cosmologically relevant halos
objects = data['Subhalo']['SubhaloLen'][subhalo_flag]
stars = data['Subhalo']['SubhaloLenType'][:,4][subhalo_flag] #how many stellar objects are present
def get_ul():
    return (data['Parameters'].attrs['UnitLength_in_cm'] * cm/h).to(Mpc)

def get_uv():
    return (data['Parameters'].attrs['UnitVelocity_in_cm_per_s']*cm/s/h).to(km/s)

def get_um():
    return (data['Parameters'].attrs['UnitMass_in_g'] * g/h).to(Msun)


def get_coordinates_tng():
    pos = data['Subhalo']['SubhaloPos'][subhalo_flag]
    CM = data['Subhalo']['SubhaloCM'][subhalo_flag]
    return np.array([pos[objects>80], CM[objects>80]]) * get_ul()

def get_vel_tng():
    vel = data['Subhalo']['SubhaloVel'][subhalo_flag]
    return vel[objects>80] * get_uv()

def get_mass_tng():
    masses = data['Subhalo']['SubhaloMassType'][subhalo_flag]
    submasses = data['Subhalo']['SubhaloMass'][subhalo_flag]
    #first is total mass, second is baryon mass, third is stellar mass with at least 80 objects, fourth is stellar mass with at least 80 stellar objects
    return (submasses[objects>80] * get_um(), np.sum(np.delete(masses[objects>80], 1, axis=1), axis=1) * get_um(), masses[objects>80][:,4] * get_um(), masses[stars>80][:,4] * get_um(), masses[objects>80][:,5] * get_um())
def get_lbox_tng():
    return data['Header'].attrs['BoxSize'] * get_ul()
def get_metallicity_tng():
    metal = data["Subhalo"]["SubhaloStarMetallicity"][subhalo_flag]
    return metal[objects>80]
def get_SFR_tng():
    SFR = data["Subhalo"]["SubhaloSFR"][subhalo_flag]
    return SFR[objects>80] * Msun / yr