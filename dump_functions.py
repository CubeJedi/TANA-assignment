def plot_rot_curve_sph(galpy_pot, coordinates,
                       vtheta_sph=False, vphi_sph=False, vtan_sph=False,
                       vphi_cyl=False,
                       vr_sph=False, vrho_cyl=False
                      ):
    assert vtheta_sph + vphi_sph + vtan_sph + vphi_cyl < 2, 'too much scatter data to plot'
    R = np.linspace(0., 2e2, int(1e5)) * kpc
    v_circ = galpy_pot.vcirc(R)
    vc_mass = np.sqrt(G*basic.calc_mass(R)/R).to(km/s)

    # data velocities
    if vtheta_sph or vphi_sph or vtan_sph or vr_sph:
        (_, vr), (_, vphi), (_, vtheta), (_, vtan) = sph_velocities(coordinates)
        if vtheta_sph:
            vS = vtheta
            name = r'$v_{\theta,\text{sph}}$'
        elif vphi_sph:
            vS = vphi
            name = r'$v_{\phi,\text{sph}}$'
        elif vtan_sph:
            vS = vtan
            name = r'$v_{\text{tan}, \text{sph}}$'
        else:
            vS = vr
            name = r'$v_{r, \text{sph}}$'
    elif vphi_cyl or vrho_cyl:
        (_, vrho), (_, vphi), _ = cyl_velocities(coordinates)
        if vphi_cyl:
            vS = vphi
            name = r'$v_{\phi,\text{cyl}}$'
        else:
            vS = vrho
            name = r'$v_{R, \text{cyl}}$'
    else:
        vS = False * km/s
    # plotting
    plt.close()

    plt.plot(
        R,
        v_circ,
        color='tab:blue',
        label=r'galpy $v_\text{circ}$'
    )

    plt.plot(
        R,
        vc_mass,
        color='tab:orange',
        label=r'$v_\text{circ, encl. mass}$'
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
    
    llim = 9e-2
    rlim = np.max(R).to_value(kpc)

    labelsize=18
    ticksize=14

    plt.xlim(left=llim, right=rlim)
    plt.ylim(bottom=0.)

    plt.xlabel(r'Radius $r$ (ckpc)', fontsize=labelsize)
    plt.ylabel(r'velocity $v$ $\left(\text{ckm}/\text{s}\right)$', fontsize=labelsize)

    plt.xticks(fontsize=ticksize)
    plt.yticks(fontsize=ticksize)

    plt.title(f'Rotation curves of the system', fontsize=labelsize)

    plt.legend(fontsize=ticksize)
    plt.show()


def calc_density_cylinder(ax_coordinates, nRbins=50, nzbins=50, scale='linear', min_particles=50, m_particle=basic.get_mass(),
                         zstart=False, zend=False, Rstart=False, Rend=False):
    # nbins in each direction
    R = ax_coordinates[0]
    # negative z-values do exist
    # but for fitting to an axis-symmetric
    # system, it does not matter
    # if they are positive or negative
    z = np.abs(ax_coordinates[2])
    if Rstart != False:
        R_bin_start = Rstart
    else:
        R_bin_start = np.min(R)
    if Rend != False:
        R_bin_end = np.nextafter(Rend, np.inf)
    else:
        R_bin_end = np.nextafter(np.max(R), np.inf)
    if zstart != False:
        z_bin_start = zstart
    else:
        z_bin_start = np.min(z)
    if zend != False:
        z_bin_end = np.nextafter(zend, np.inf)
    else:
        z_bin_end = np.nextafter(np.max(z), np.inf)
    if scale == 'linear':
        R_edges = np.linspace(R_bin_start, R_bin_end, nRbins+1)
        R_centers = (R_edges[:-1] + R_edges[1:])/2
        z_edges = np.linspace(z_bin_start, z_bin_end, nzbins+1)
        z_centers = (z_edges[:-1] + z_edges[1:])/2
    elif scale == 'log':
        R_edges = np.geomspace(R_bin_start, R_bin_end, nRbins+1)
        R_centers = np.sqrt(R_edges[:-1] * R_edges[1:])
        z_edges = np.geomspace(z_bin_start, z_bin_end, nzbins+1)
        z_centers = np.sqrt(z_edges[:-1] * z_edges[1:])/2
    else:
        raise ValueError('Scale can only be log or linear')
    counts, _, _ = np.histogram2d(R, z, bins=(R_edges, z_edges))
    #counts, R_edges, z_edges = np.histogram2d(R, z, bins=(R_edges, z_edges))
    RR, zz = np.meshgrid(R_edges, z_edges)
    is_valid = (counts >= min_particles)
    V_shells = np.pi * np.einsum('i,j->ij',(z_edges[1:] - z_edges[:-1]), (R_edges[1:]**2 - R_edges[:-1]**2))
    # calculate density
    dens = counts * m_particle / V_shells
    dens = dens[is_valid]
    centers_ij = np.zeros((nbins, nbins, 2))
    for i, rho_c in enumerate(R_centers):
        for j, z_c in enumerate(z_centers):
            centers_ij[i, j, :] += np.array([i, j])
    centers_ij = centers_ij[is_valid]
    # estimate expectation value for Poissonian distribution
    # estimated expectation value is sampled density (or thus sampled counts)
    var_est = counts[is_valid]
    dens_err = m_particle * np.sqrt(var_est) / V_shells[is_valid]
    R_centers_valid = R_centers[centers_ij[:,0].astype(int)]
    z_centers_valid = z_centers[centers_ij[:,1].astype(int)]
    return dens, dens_err, (centers_ij, R_centers_valid, z_centers_valid)


def combine_data(ax_coordinates, rswitch, nRbins=50, nzbins=50, min_particles=50, m_particle=basic.get_mass(),
                zstart=False, zend=False, Rstart=False, Rend=False):
    # rswitch is the radius at which it
    # switches from log to lin
    # nbins in each region
    # min_particles is min number of particles in each bin
    lin_rho, lin_rho_err, (lin_RR, lin_zz) = calc_density_spheroid(
        ax_coordinates,
        nRbins=nRbins,
        nzbins=nzbins,
        scale='linear',
        min_particles=min_particles,
        m_particle=m_particle,
        Rend=Rend,
        zend=zend
    )

    log_rho, log_rho_err, (log_RR, log_zz) = calc_density_spheroid(
        ax_coordinates,
        nRbins=nRbins,
        nzbins=nzbins,
        scale='log',
        min_particles=min_particles,
        m_particle=m_particle,
        Rstart=Rstart,
        zstart=zstart
    )
    #
    log_r = np.sqrt(log_RR**2 + log_zz**2)
    lin_r = np.sqrt(lin_RR**2 + lin_zz**2)
    log_con = log_r < rswitch
    lin_con = lin_r < rswitch
    #print(f'log con =',log_con)
    #print(f'lin con =', lin_con)
    '''
    # indices of switch
    log_q = np.sum(np.where(log_r < rswitch, 1, 0)) - 1
    lin_q = np.sum(np.where(lin_r < rswitch, 1, 0)) - 1
    print(f'log q =',log_q)
    print()
    print(f'lin q =', lin_q)
    log_R, log_z = log_RR[0][:log_q+1], log_zz[0][:log_q+1]
    lin_R, lin_z = lin_RR[0][lin_q+1:], lin_zz[0][lin_q+1:]
    '''
    log_R_valid, log_z_valid = np.where(log_con, log_RR, np.nan), np.where(log_con, log_zz, np.nan)
    lin_R_valid, lin_z_valid = np.where(lin_con, lin_RR, np.nan), np.where(lin_con, lin_zz, np.nan)

    dens_new = np.zeros((log_rho.shape[0] + lin_rho.shape[0], log_rho.shape[1] + lin_rho.shape[1])) * Msun/pc**3
    print(f'dens new', dens_new, dens_new.shape)
    '''
    #
    tup_log_old = (log_rho, log_rho_err, log_R_centers, log_z_centers)
    tup_log_new = []
    for a in tup_log_old:
        va = a[:log_q+1]
        tup_log_new.append(va)
    tup_log_new = tuple(tup_log_new)
    #
    tup_lin_old = (lin_rho, lin_rho_err, lin_R_centers, lin_z_centers)
    tup_lin_new = []
    for a in tup_lin_old:
        va = a[lin_q+1:]
        tup_lin_new.append(va)
    tup_lin_new = tuple(tup_lin_new)
    #
    '''
    rho = np.concatenate((tup_log_new[0], tup_lin_new[0]))
    rho_err = np.concatenate((tup_log_new[1], tup_lin_new[1]))
    Rcenters = np.concatenate((tup_log_new[2], tup_lin_new[2]))
    zcenters = np.concatenate((tup_log_new[3], tup_lin_new[3]))
    return (rho, rho_err, Rcenters, zcenters)




def combine_data(ax_coordinates, rswitch, nRbins=50, nzbins=50, min_particles=50, m_particle=basic.get_mass(),
                zstart=False, zend=False, Rstart=False, Rend=False):
    # rswitch is the radius at which it
    # switches from log to lin
    # nbins in each region
    # min_particles is min number of particles in each bin
    lin_rho, lin_rho_err, (_, lin_R_centers, lin_z_centers) = calc_density_spheroid(
        ax_coordinates,
        nRbins=nRbins,
        nzbins=nzbins,
        scale='linear',
        min_particles=min_particles,
        m_particle=m_particle,
        Rend=Rend,
        zend=zend
    )

    log_rho, log_rho_err, (_, log_R_centers, log_z_centers) = calc_density_spheroid(
        ax_coordinates,
        nRbins=nRbins,
        nzbins=nzbins,
        scale='log',
        min_particles=min_particles,
        m_particle=m_particle,
        Rstart=Rstart,
        zstart=zstart
    )
    #
    log_r = np.sqrt(log_R_centers**2 + log_z_centers**2)
    lin_r = np.sqrt(lin_R_centers**2 + lin_z_centers**2)
    # indices of switch
    log_q = np.sum(np.where(log_r < rswitch, 1, 0)) - 1
    lin_q = np.sum(np.where(lin_r < rswitch, 1, 0)) - 1
    #
    tup_log_old = (log_rho, log_rho_err, log_R_centers, log_z_centers)
    tup_log_new = []
    for a in tup_log_old:
        va = a[:log_q+1]
        tup_log_new.append(va)
    tup_log_new = tuple(tup_log_new)
    #
    tup_lin_old = (lin_rho, lin_rho_err, lin_R_centers, lin_z_centers)
    tup_lin_new = []
    for a in tup_lin_old:
        va = a[lin_q+1:]
        tup_lin_new.append(va)
    tup_lin_new = tuple(tup_lin_new)
    #
    rho = np.concatenate((tup_log_new[0], tup_lin_new[0]))
    rho_err = np.concatenate((tup_log_new[1], tup_lin_new[1]))
    Rcenters = np.concatenate((tup_log_new[2], tup_lin_new[2]))
    zcenters = np.concatenate((tup_log_new[3], tup_lin_new[3]))
    return (rho, rho_err, Rcenters, zcenters)






#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################
#####################################################################




# failed version of  ax_model
import numpy as np
import astropy
from astropy.units import pc, Msun, kpc
import astropy.utils.masked as ma
from astropy.utils.masked import Masked
from numpy.linalg import norm
from scipy.optimize import curve_fit as fit
import pickle
import matplotlib
import matplotlib.pyplot as plt
import basic
import galpy
from galpy.util import conversion
from galpy import potential
from scipy import special


def power_law_exp_ax(X, eps=1., alpha=1., c=80000, amp_rho=0.1, quantities=False):
    if quantities:
        R, z = X
        rn = np.sqrt(R**2 + eps**2 * z**2)
        dens = amp_rho * (1.0*kpc/rn)**alpha * np.exp( - (rn/c)**2)
        return dens
    # 1.0 in kpc
    R, z = X
    rn = np.sqrt(R**2 + eps**2 * z**2)
    dens = amp_rho * (1.0/rn)**alpha * np.exp(- (rn/c)**2)
    return dens


name = 'power-law-exp'

eps_min, eps_max = 1e-1, 1e1
alpha_min, alpha_max = 1e-2, 2.0
c_min, c_max = 1e0, 5e2 # in kpc
amp_rho_min, amp_rho_max = 1e-5, 1e3

eps_guess = 1.1
alpha_guess = 1.5
c_guess = 80.0 # in kpc
amp_rho_guess = 1e-3

bounds = (
    [eps_min, alpha_min, c_min, amp_rho_min],
    [eps_max, alpha_max, c_max, amp_rho_max]
)

guess = (eps_guess, alpha_guess, c_guess, amp_rho_guess)

pnames = ('eps', 'alpha', 'c', 'rho')


def opt_fit(xdata, ydata, sigma, savefile=None):
    chi_list = []
    if type(ydata) == astropy.utils.masked.core.MaskedQuantity:
        Ydata = (ma.get_data_and_mask(ydata[~ydata.mask])[0]).to_value(Msun/pc**3)
        Sigma = (ma.get_data_and_mask(sigma[~ydata.mask])[0]).to_value(Msun/pc**3)
        _Xdata = (ma.get_data_and_mask(xdata[~ydata.mask])[0]).to_value(kpc)
        Xdata = np.array([_Xdata[0].to_value(kpc), _Xdata[1].to_value(kpc)])
    else:
        _Ydata = ydata.copy()
        _Sigma = sigma.copy()
        _Xdata = xdata.copy()
        if type(_Xdata[0]) == astropy.units.quantity.Quantity:
            Xdata = np.array([_Xdata[0].to_value(kpc), _Xdata[1].to_value(kpc)])
        else:
            Xdata = _Xdata
        if type(_Ydata) == astropy.units.quantity.Quantity:
            Ydata = _Ydata.to_value(Msun/pc**3)
        else:
            Ydata = _Ydata
        if type(_Sigma) == astropy.units.quantity.Quantity:
            Sigma = _Sigma.to_value(Msun/pc**3)
        else:
            Sigma = _Sigma
    lbounds, ubounds = bounds[0], bounds[1]
    function = power_law_exp_ax
    c_index = int(np.argmin(np.abs(np.array(guess) - c_guess)))
    interval = np.linspace(lbounds[c_index]+1e-3, ubounds[c_index]-1e-3, 2000, endpoint=False)
    chi_list = []
    for i, c in enumerate(interval):
            iguess = list(guess)
            iguess[c_index] = c
            iguess = tuple(iguess)
            ipopt, _ = fit(
                function,
                Xdata,
                Ydata,
                sigma=Sigma,
                p0=iguess,
                bounds=bounds,
                method='trf',
                maxfev=500000
            )
            iobs = function(Xdata, *ipopt)
            ichi2 = np.sum(((Ydata-iobs)/Sigma)**2)
            chi_list.append(ichi2)
    #
    chi_list = np.array(chi_list)
    chi2 = np.min(chi_list)
    q = np.argmin(chi_list)
    fguess = list(guess)
    fguess[c_index] = interval[q]
    fguess = tuple(fguess)
    fpopt, fcov = fit(
            function,
            Xdata,
            Ydata,
            sigma=Sigma,
            p0=fguess,
            bounds=bounds,
            method='trf',
            maxfev=500000
        )
    fit_results = (fpopt, fcov, chi2)
    if savefile:
        with open(savefile, 'wb') as svfl:
            pickle.dump(fit_results, svfl)
    return fit_results


def calc_density_cylinder(ax_coordinates, nRbins=50, nzbins=50, scale='linear', min_particles=50, m_particle=basic.get_mass(),
                         zstart=False, zend=False, Rstart=False, Rend=False):
    # nbins in each direction
    R = ax_coordinates[0]
    # negative z-values do exist
    # but for fitting to an axis-symmetric
    # system, it does not matter
    # if they are positive or negative
    z = np.abs(ax_coordinates[2])
    if Rstart != False:
        R_bin_start = Rstart
    else:
        R_bin_start = np.min(R)
    if Rend != False:
        R_bin_end = np.nextafter(Rend, np.inf)
    else:
        R_bin_end = np.nextafter(np.max(R), np.inf)
    if zstart != False:
        z_bin_start = zstart
    else:
        z_bin_start = np.min(z)
    if zend != False:
        z_bin_end = np.nextafter(zend, np.inf)
    else:
        z_bin_end = np.nextafter(np.max(z), np.inf)
    if scale == 'linear':
        R_edges = np.linspace(R_bin_start, R_bin_end, nRbins+1)
        R_centers = (R_edges[:-1] + R_edges[1:])/2
        z_edges = np.linspace(z_bin_start, z_bin_end, nzbins+1)
        z_centers = (z_edges[:-1] + z_edges[1:])/2
    elif scale == 'log':
        R_edges = np.geomspace(R_bin_start, R_bin_end, nRbins+1)
        R_centers = np.sqrt(R_edges[:-1] * R_edges[1:])
        z_edges = np.geomspace(z_bin_start, z_bin_end, nzbins+1)
        z_centers = np.sqrt(z_edges[:-1] * z_edges[1:])/2
    else:
        raise ValueError('Scale can only be log or linear')
    # We don't want issues with evaluations of the PLED function
    R_edges=  R_edges[R_edges > 0.1*kpc]
    z_edges = z_edges[z_edges > 0.1*kpc]
    counts, R_edges, z_edges = np.histogram2d(R, z, bins=(R_edges, z_edges))
    counts = counts.T
    RR, zz = np.meshgrid(R_edges, z_edges)
    if scale == 'linear':
        RR_centers = (RR[1:,1:]+RR[:-1,:-1])/2
        zz_centers = (zz[1:,1:]+zz[:-1,:-1])/2
    if scale == 'log':
        RR_centers = np.sqrt(RR[1:,1:]*RR[:-1,:-1])
        zz_centers = np.sqrt(zz[1:,1:]*zz[:-1,:-1])
    is_valid = (counts >= min_particles)
    #V_shells = np.pi * np.einsum('i,j->ij',(z_edges[1:] - z_edges[:-1]), (R_edges[1:]**2 - R_edges[:-1]**2))
    Vout = np.pi * zz[1:,1:] * RR[1:,1:]**2
    Vin = np.pi * zz[:-1,:-1] * RR[:-1,:-1]**2
    V_shells = (Vout-Vin)
    # calculate density
    dens = counts * m_particle / V_shells
    dens = np.where(is_valid, dens, np.nan*Msun/pc**3)
    '''
    centers_ij = np.zeros((nRbins, nzbins, 2))
    for i, rho_c in enumerate(R_centers):
        for j, z_c in enumerate(z_centers):
            centers_ij[i, j, :] += np.array([i, j])
    centers_ij = centers_ij[is_valid]
    '''
    # estimate expectation value for Poissonian distribution
    # estimated expectation value is sampled density (or thus sampled counts)
    var_est = np.where(is_valid, counts, np.nan)
    dens_err = m_particle * np.sqrt(var_est) / np.where(is_valid, V_shells, np.nan * V_shells.unit)
    '''
    R_centers_valid = R_centers[centers_ij[:,0].astype(int)]
    z_centers_valid = z_centers[centers_ij[:,1].astype(int)]
    '''
    return dens, dens_err, (RR_centers, zz_centers)


def combine_data(ax_coordinates, rswitch, nRbins=50, nzbins=50, min_particles=50, m_particle=basic.get_mass(),
                zstart=False, zend=False, Rstart=False, Rend=False):
    # rswitch is the radius at which it
    # switches from log to lin
    # nbins in each region
    # min_particles is min number of particles in each bin
    lin_rho, lin_rho_err, (lin_RR, lin_zz) = calc_density_cylinder(
        ax_coordinates,
        nRbins=nRbins,
        nzbins=nzbins,
        scale='linear',
        min_particles=min_particles,
        m_particle=m_particle,
        Rend=Rend,
        zend=zend
    )

    log_rho, log_rho_err, (log_RR, log_zz) = calc_density_cylinder(
        ax_coordinates,
        nRbins=nRbins,
        nzbins=nzbins,
        scale='log',
        min_particles=min_particles,
        m_particle=m_particle,
        Rstart=Rstart,
        zstart=zstart
    )
    #
    log_r = np.sqrt(log_RR**2 + log_zz**2)
    lin_r = np.sqrt(lin_RR**2 + lin_zz**2)
    log_con = (log_r < rswitch) * (log_r > 0.1*kpc)
    lin_con = (lin_r > rswitch) * (lin_r > 0.1*kpc)
    R_new, z_new = [], []
    row_log, column_log = [], []
    row_lin, column_lin = [], []
    
    for row_i, arr in enumerate(log_con):
        for col_j, v in enumerate(arr):
            if v:
                row_log.append(row_i)
                column_log.append(col_j)
                R_new.append(log_RR[0,:][col_j].to_value(kpc))
                z_new.append(log_zz[:,0][row_i].to_value(kpc))
    for row_i, arr in enumerate(lin_con):
        for col_j, v in enumerate(arr):
            if v:
                row_lin.append(row_i)
                column_lin.append(col_j)
                R_new.append(lin_RR[0,:][col_j].to_value(kpc))
                z_new.append(lin_zz[:,0][row_i].to_value(kpc))
    R_new, z_new = np.array(R_new) *kpc, np.array(z_new) * kpc
    RR_new, zz_new = np.meshgrid(R_new, z_new)
    dens_new = np.zeros(RR_new.shape) * Msun/pc**3
    dens_err_new = np.zeros(RR_new.shape) * Msun/pc**3
    for row_i, arr in enumerate(log_con):
        for col_j, v in enumerate(arr):
            if v:
                dens_new[row_i, col_j] += log_rho[row_i, col_j]
                dens_err_new[row_i, col_j] += log_rho_err[row_i, col_j]
    for row_i, arr in enumerate(lin_con):
        for col_j, v in enumerate(arr):
            if v:
                dens_new[len(row_log) + row_i, len(column_log) + col_j] += lin_rho[row_i, col_j]
                dens_err_new[len(row_log) + row_i, len(column_log) + col_j] += lin_rho_err[row_i, col_j]

    return (dens_new, dens_err_new, RR_new, zz_new)