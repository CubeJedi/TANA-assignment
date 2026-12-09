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