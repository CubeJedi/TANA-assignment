import numpy as np
from numpy.linalg import norm
import sph_models as SM
from scipy.optimize import curve_fit as fit
import astropy
from astropy.units import Msun, pc, kpc
import astropy.utils.masked
from astropy.utils.masked import Masked
import pickle
import matplotlib
import matplotlib.pyplot as plt

def opt_fit(cat_index, func_index, xdata, ydata, yerr):
    chi_list = []
    guess_default = SM.categories[cat_index][2]
    pbounds = SM.categories[cat_index][1]
    lbounds, ubounds = pbounds[0], pbounds[1]
    function = SM.functions[func_index]
    b_index = int(np.argmin(np.abs(np.array(guess_default) - SM.b_guess)))
    interval = np.linspace(lbounds[b_index]+1e-3, ubounds[b_index]-1e-3, 2000, endpoint=False)
    for i, b in enumerate(interval):
        iguess = list(guess_default)
        iguess[b_index] = b
        iguess = tuple(iguess)
        ipopt, _ = fit(
            function,
            xdata,
            ydata,
            sigma=yerr,
            p0=iguess,
            bounds=pbounds,
            method='trf',
            maxfev=500000
        )
        iobs = function(xdata, *ipopt)
        ichi2 = np.sum(((ydata-iobs)/yerr)**2)
        chi_list.append(ichi2)
    # now find the best value for b
    chi_list = np.array(chi_list)
    chi2 = np.min(chi_list)
    q = np.argmin(chi_list)
    fguess = list(guess_default)
    fguess[b_index] = interval[q]
    fguess = tuple(fguess)
    fpopt, fcov = fit(
            function,
            xdata,
            ydata,
            sigma=yerr,
            p0=fguess,
            bounds=pbounds,
            method='trf',
            maxfev=500000
        )
    return (func_index, fpopt, fcov, chi2)


def fit_models(xdata, ydata, sigma, savefile=None, show_progress=False):
    fit_results = {}
    chi2_set = {}
    if type(ydata) == astropy.utils.masked.core.MaskedQuantity:
        Ydata = ydata[~ydata.mask]
        Sigma = sigma[~ydata.mask]
        Xdata = xdata[~ydata.mask]
    else:
        Ydata = ydata.copy()
        Sigma = sigma.copy()
        Xdata = xdata.copy()
    
    for key, value in SM.categories.items():
        indices = value[0]
        for index in indices:
            name = SM.names[index]
            print(f'{name} (cat. {key}) started fitting!')
            did_fit = opt_fit(
                key,
                index,
                Xdata.to_value(pc),
                Ydata.to_value(Msun/pc**3),
                Sigma.to_value(Msun/pc**3)
            )
            fit_results[name] = did_fit
            chi2_set[name] = float(did_fit[3])
            print(f'{name} finished fitting!')
            print('############################')
    find_norm = []
    for _, value in chi2_set.items():
        find_norm.append(value)
    chi2_norm = np.min(np.array(find_norm))
    fit_results['chi2_norm'] = chi2_norm
    if savefile:
        with open(savefile, 'wb') as svfl:
            pickle.dump(fit_results, svfl)
    return fit_results, chi2_set, chi2_norm


def plot_sph_fits(xdata, ydata, sigma, fit_results, save=False, show_info=False):
    chi2_norm = fit_results['chi2_norm']
    for keyc, valuec in SM.categories.items():
        plt.close()
        plt.errorbar(
            xdata.to_value(pc),
            ydata.to_value(Msun/pc**3),
            yerr=sigma.to_value(Msun/pc**3),
            fmt='o', ls='none',
            color='black',
            capsize=2,
            markersize=4,
            label='particle data',
            zorder=4
        )
        
        rtest = np.linspace(5e2, 2e5, num=10**5)
        
        colours = ('tab:blue', 'tab:orange', 'tab:green',
                   'tab:red', 'tab:purple', 'tab:pink'
        )
        styles = ('solid', 'dotted', 'dashed')
        
        for j, index in enumerate(valuec[0]):
            name = SM.names[index]
            function = SM.functions[fit_results[name][0]]
            params = fit_results[name][1]
            chi2 = fit_results[name][3]
            plt.plot(
                rtest,
                function(rtest, *params),
                color=colours[j%6],
                ls=styles[j//6],
                label=name
            )
            if show_info:
                pguess = valuec[2]
                pnames = valuec[3]
                perr = np.sqrt(np.diag(fit_results[name][2]))
                print(f'#####{name}#####')
                for i, v in enumerate(params):
                    print(f'{pnames[i]} guess: {pguess[i]:.2e}')
                    print(f'{pnames[i]}: {v:.2e} pm {perr[i]:.2e}')
                print()
                print(f'chi2 = {chi2:.2e}')
                print(f'chi2 (normalized) = {(chi2/chi2_norm):.2e}')
                print()
        
        llim = 5e2
        rlim = 2e5
            
        plt.xlim(left=llim, right=rlim)
        plt.ylim(bottom=3e-8, top=2e-1)
            
        labelsize=18
        ticksize=14
            
        plt.xlabel(r'Radius $r$ (pc)', fontsize=labelsize)
        plt.ylabel(r'Density $\rho$ $\left(M_\odot/\text{pc}^3\right)$', fontsize=labelsize)
            
        plt.xticks(fontsize=ticksize)
        plt.yticks(fontsize=ticksize)
            
        plt.loglog()
        plt.grid()
        plt.legend(
            loc='upper left', bbox_to_anchor=(1.04, 0.98),
            fancybox=True, ncol=2
            )
        if save:
            plt.savefig(f'images/spherical/fits/cat{keyc}.pdf')
        plt.show()