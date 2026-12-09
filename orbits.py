import numpy as np
import astropy
from astropy.units import Myr, km, s, rad, kpc
import transform
from transform import transform_cylindrical as tc
import velocities
from velocities import cyl_velocities as cv
import galpy
from galpy import potential
from galpy.orbit import Orbit
import matplotlib
import matplotlib.pyplot as plt


def plot_orbits(coordinates, galpy_pot, particle_list=False, Nmax=9, tres=1e5, save=False):
    R, phi, z = tc(coordinates)
    (_, vR, _), (_, vphi, _), (_, vz, _) = cv(coordinates)
    pot_coords = galpy_pot(R, z).to(km**2/s**2)
    pot_data = np.load('potentials_km.npy') * km**2/s**2
    pot_coords += - (np.max(pot_coords)) + np.max(pot_data)
    bound = (0.5*(vR**2+vphi**2+vz**2) + pot_coords < 0. * km**2/s**2)
    q_bound = np.argwhere(bound).flatten()
    L = transform.ang_mom(coordinates)
    N = 0
    done = []
    if np.any(particle_list):
        for V in particle_list:
            q, azi = V
            o = Orbit([
                R[q],
                vR[q],
                vphi[q],
                z[q],
                vz[q],
                phi[q]
            ])
            print(f'Orbit of particle with index {q}')
            TP = np.abs(o.Tp(pot=galpy_pot))
            time = np.linspace(0., 5*TP.value, int(tres)) * TP.unit
            o.integrate(time, galpy_pot)
            o.plot(d1='x', d2='y')
            
            X = o.x(time).to(kpc)
            Y = o.y(time).to(kpc)
            Z = o.z(time).to(kpc)
            
            plt.close()
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
            # Plot the surface
            ax.plot(X, Y, Z)
            ax.set_xlabel(r'$x$ (ckpc)')
            ax.set_ylabel(r'$y$ (ckpc)')
            ax.set_zlabel(r'$z$ (ckpc)')
            ax.view_init(azim=azi, elev=30)
            plt.title(f'Orbit of particle with index {q}')
            if save:
                plt.savefig(f'images/orbits/{q}.pdf', bbox_inches='tight')
            plt.show()
    else:
        N_bound = []
        while N < Nmax:
            dice = np.random.randint(0, len(q_bound)-1)
            if dice in done:
                pass
            q = q_bound[dice]
            o = Orbit([
                R[q],
                vR[q],
                vphi[q],
                z[q],
                vz[q],
                phi[q]
            ])
            print(f'Orbit of particle with index {q}')
            TP = np.abs(o.Tp(pot=galpy_pot))
            time = np.linspace(0., 5*TP.value, int(tres)) * TP.unit
            o.integrate(time, galpy_pot)
            o.plot(d1='x', d2='y')
            
            X = o.x(time).to(kpc)
            Y = o.y(time).to(kpc)
            Z = o.z(time).to(kpc)

            for azi in (20, 30, 45, 60, 70):
                plt.close()
                fig = plt.figure()
                ax = fig.add_subplot(111, projection='3d')
                # Plot the surface
                ax.plot(X, Y, Z)
                ax.set_xlabel(r'$x$ (ckpc)')
                ax.set_ylabel(r'$y$ (ckpc)')
                ax.set_zlabel(r'$z$ (ckpc)')
                ax.view_init(azim=azi, elev=30)
                plt.show()
            done.append(dice)
            N += 1
            N_bound.append(q)