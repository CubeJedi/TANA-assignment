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