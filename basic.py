import numpy as np
import h5py
from astropy.units import s, cm, Mpc, km, g, Msun

data = h5py.File('cutout_892678.hdf5','r')

h = data['Header'].attrs['HubbleParam']

def get_ul():
    return (data['Header'].attrs['UnitLength_in_cm']*cm/h).to(Mpc)

def get_uv():
    return (data['Header'].attrs['UnitVelocity_in_cm_per_s']*cm/s/h).to(km/s)

def get_um():
    return (data['Header'].attrs['UnitMass_in_g'] * g/h).to(Msun)


def get_coordinates():
    return data['PartType1']['Coordinates'] * get_ul()

def get_vel():
    return data['PartType1']['Velocities'] * get_uv()

def get_mass():
    return (data['Header'].attrs['MassTable'] * get_um())[1]