import numpy as np
from numpy.linalg import norm
import sph_models as SM
from scipy.optimize import curve_fit as fit
import astropy
from astropy.units import Msun, pc, kpc
import astropy.utils.masked as ma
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
    if cat_index not in ('8', '9'):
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
    else:
        print(f'sucessfully changed statement for category 8 or 9')
        fpopt, fcov = fit(
            function,
            xdata,
            ydata,
            sigma=yerr,
            p0=guess_default,
            bounds=pbounds,
            method='trf',
            maxfev=500000
        )
        obs = function(xdata, *fpopt)
        chi2 = np.sum(((ydata-obs)/yerr)**2)
        return (func_index, fpopt, fcov, chi2)


def fit_models(xdata, ydata, sigma, savefile=None, show_progress=False):
    _fit_results = {}
    chi2_set = {}
    if type(ydata) == astropy.utils.masked.core.MaskedQuantity:
        Ydata = ma.get_data_and_mask(ydata[~ydata.mask])[0]
        Sigma = ma.get_data_and_mask(sigma[~ydata.mask])[0]
        Xdata = ma.get_data_and_mask(xdata[~ydata.mask])[0]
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
                Xdata.to_value(kpc),
                Ydata.to_value(Msun/pc**3),
                Sigma.to_value(Msun/pc**3)
            )
            # did_fit returns 4 values
            _fit_results[name] = did_fit
            chi2_set[name] = float(did_fit[3])
            print(f'{name} finished fitting!')
            print('############################')
    find_norm = []
    for _, value in chi2_set.items():
        find_norm.append(value)
    chi2_norm = np.min(np.array(find_norm))
    _fit_results['chi2_norm'] = chi2_norm
    if savefile:
        print(f'saved it to {savefile}!')
        with open(savefile, 'wb') as svfl:
            pickle.dump(_fit_results, svfl)
    return _fit_results, chi2_set, chi2_norm


def plot_sph_fits(xdata, ydata, sigma, Fit_results, save=False, show_info=False):
    chi2_norm = Fit_results['chi2_norm']
    for keyc, valuec in SM.categories.items():
        plt.close()
        plt.errorbar(
            xdata.to_value(kpc),
            ydata.to_value(Msun/pc**3),
            yerr=sigma.to_value(Msun/pc**3),
            fmt='o', ls='none',
            color='black',
            capsize=2,
            markersize=4,
            label='particle data',
            zorder=4
        )
        
        rtest = np.linspace(5e-1, 2e2, num=10**5)
        
        colours = ('tab:blue', 'tab:orange', 'tab:green',
                   'tab:red', 'tab:purple', 'tab:pink'
        )
        styles = ('solid', 'dotted', 'dashed')
        
        for j, index in enumerate(valuec[0]):
            # the index here is a function index
            name = SM.names[index]
            function = SM.functions[Fit_results[name][0]]
            params = Fit_results[name][1]
            chi2 = Fit_results[name][3]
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
                perr = np.sqrt(np.diag(Fit_results[name][2]))
                print(f'#####{name}#####')
                for i, v in enumerate(params):
                    print(f'{pnames[i]} guess: {pguess[i]:.2e}')
                    print(f'{pnames[i]}: {v:.2e} pm {perr[i]:.2e}')
                print()
                print(f'chi2 = {chi2:.2e}')
                print(f'chi2 (normalized) = {(chi2/chi2_norm):.2e}')
                print()
        
        llim = 5e-1
        rlim = 2e2
            
        plt.xlim(left=llim, right=rlim)
        plt.ylim(bottom=3e-8, top=2e-1)
            
        labelsize=18
        ticksize=14
            
        plt.xlabel(r'Radius $r$ (ckpc)', fontsize=labelsize)
        plt.ylabel(r'Density $\rho$ $\left(M_\odot/\text{cpc}^3\right)$', fontsize=labelsize)
            
        plt.xticks(fontsize=ticksize)
        plt.yticks(fontsize=ticksize)
            
        plt.loglog()
        plt.grid()
        plt.legend(
            ncol=2
            )
        '''
        plt.legend(
            loc='upper left', bbox_to_anchor=(1.04, 0.98),
            fancybox=True, ncol=2
            )
        '''
        if save:
            plt.savefig(f'images/fitting/spherical/cat{keyc}.pdf', bbox_inches='tight')
        plt.show()