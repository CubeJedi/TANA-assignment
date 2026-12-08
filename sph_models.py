import numpy as np
import astropy.units
from astropy.units import pc, Msun, kpc

def burkert_density(r, b, amp_rho):
    return amp_rho / (1+r/b)/(1+(r/b)**2)


def double_power_law_density(r, alpha, beta, b, amp_M):
    return amp_M/(4 * np.pi * b**3) /((r/b)**alpha*(1+r/b)**(beta-alpha))


def cored_dehnen_density(r, b, amp_M):
    return amp_M/(12 * np.pi * b**3) / (1+r/b)**4


def dehnen_density(r, alpha, b, amp_M):
    return amp_M * (3-alpha)/(4*np.pi * b**3)/((r/b)**alpha * (1+r/b)**(4-alpha))


def einasto_density(r, alpha, b, amp_rho):
    return amp_rho * np.exp(-(r/b)**(1/alpha))


def exp_trunc_NFW_density(r, b, c, amp_rho):
    return amp_rho * np.exp(-r/c) / (4*np.pi*b**3 * (1+r/b)**2)


def hernquist_density(r, b, amp_M):
    return amp_M/(4*np.pi * b**3) /(r/b * (1+r/b)**3)


def homogeneous_density(r, b, amp_rho):
    return np.where(r <= b, np.full(r.shape, amp_rho), np.zeros(r.shape)*amp_rho)


def jaffe_density(r, b, amp_M):
    return amp_M/(4*np.pi*b**3)/((r/b)**2 * (1+r/b)**2)


def NFW_density(r, b, amp_M):
    return amp_M/(4*np.pi*b**3)/(r/b * (1+r/b)**2)


def plummer_density(r, b, amp_M):
    return amp_M/(4*np.pi*b**3)/((1+r**2/b**2)**(5/2))
    

# 11. b only appears as multiplicative factor => change
#def power_law_density(r, alpha, b, amp_M):
    #return amp_M/b**3 * (b/r)**alpha
# alpha, b, amp_M => alpha, amp_rho => new category 9

def power_law_density(r, alpha, amp_rho):
    # 1.0 in units of distance
    return amp_rho * (1.0/r)**alpha


# 12. b only appears as a multiplicative factor
#def power_law_exp_density(r, alpha, b, c, amp_rho):
    #return amp_rho * (b/r)**alpha * np.exp(-(r/c)**2)

# alpha, b, c, amp_rho => alpha, c, amp_rho => changes category 8

def power_law_exp_density(r, alpha, c, amp_rho):
    return amp_rho * (1.0/r)**alpha * np.exp(-(r/c)**2)


def pseudo_isothermal_density(r, b, amp_M):
    return amp_M/(4*np.pi*b**3) / (1+(r/b)**2)


def trunc_hernquist_density(r, alpha, b, c, amp_M):
    return amp_M/(4*np.pi*b**3)/(r/b)/(1+r/b)**3*(c**2/(r**2+c**2))**alpha


def trunc_NFW_density(r, alpha, b, c, amp_M):
    return amp_M/(4*np.pi*b**3)/(r/b)/(1+r/b)**2*(c**2/(r**2+c**2))**alpha

functions = (
    burkert_density, double_power_law_density, cored_dehnen_density,
    dehnen_density, einasto_density, exp_trunc_NFW_density,
    hernquist_density, homogeneous_density, jaffe_density,
    NFW_density, plummer_density, power_law_density,
    power_law_exp_density, pseudo_isothermal_density,
    trunc_hernquist_density, trunc_NFW_density    
)

names = []
for f in functions:
    ID = str(f)
    fullname = ID.split(' ')[1]
    splitname = (fullname.split('_')[:-1])
    name = '-'.join(splitname)
    names.append(name)

names= tuple(names)

alpha_min, alpha_max = 1e-2, 1e2
beta_min, beta_max = 1e-2, 1e2
b_min, b_max = 1e-2, 3e2 # in kpc
c_min, c_max = 1e-2, 3e2 # in kpc
amp_M_min, amp_M_max = 0., np.inf
amp_rho_min, amp_rho_max = 0., np.inf

alpha_guess = 2.6
beta_guess = 15.4
b_guess = 2.0 # in kpc
c_guess = 80.0 # in kpc
amp_M_guess = 1.5e11
amp_rho_guess = 1e-1 # in Msun/pc3

bounds1 = (
    [b_min, amp_M_min], [b_max, amp_M_max]
)

bounds2 = (
    [b_min, amp_rho_min], [b_max, amp_rho_max]
)

bounds3 = (
    [alpha_min, beta_min, b_min, amp_M_min],
    [alpha_max, beta_max, b_max, amp_M_max]
)

bounds4 = (
    [alpha_min, b_min, amp_M_min],
    [alpha_max, b_max, amp_M_max]
)

bounds5 = (
    [alpha_min, b_min, amp_rho_min],
    [alpha_max, b_max, amp_rho_max]
)

bounds6 = (
    [b_min, c_min, amp_rho_min],
    [b_max, c_max, amp_rho_max]
)

bounds7 = (
    [alpha_min, b_min, c_min, amp_M_min],
    [alpha_max, b_max, c_max, amp_M_max]
)

bounds8 = (
    [alpha_min, c_min, amp_rho_min],
    [alpha_max, c_max, amp_rho_max]
)

bounds9 = (
    [alpha_min, amp_rho_min],
    [alpha_max, amp_rho_max]
)

guess1 = (b_guess, amp_M_guess)
guess2 = (b_guess, amp_rho_guess)

guess3 = (alpha_guess, beta_guess, b_guess, amp_M_guess)

guess4 = (alpha_guess, b_guess, amp_M_guess)
guess5 = (alpha_guess, b_guess, amp_rho_guess)

guess6 = (b_guess, c_guess, amp_rho_guess)

guess7 = (alpha_guess, b_guess, c_guess, amp_M_guess)
guess8 = (alpha_guess, c_guess, amp_rho_guess)

guess9 = (alpha_guess, amp_rho_guess)

pnames1 = ('b', 'M')
pnames2 = ('b', 'rho')
pnames3 = ('alpha', 'beta', 'b', 'M')
pnames4 = ('alpha', 'b', 'M')
pnames5 = ('alpha', 'b', 'rho')
pnames6 = ('b', 'c', 'rho')
pnames7 = ('alpha', 'b', 'c', 'M')
pnames8 = ('alpha', 'c', 'rho')
pnames9 = ('alpha', 'rho')

categories = {
    '1': ((2, 6, 8, 9, 10, 13), bounds1, guess1, pnames1),
    '2': ((0, 7), bounds2, guess2, pnames2),
    '3': ((1,), bounds3, guess3, pnames3),
    '4': ((3,), bounds4, guess4, pnames4),
    '5': ((4,), bounds5, guess5, pnames5),
    '6': ((5,), bounds6, guess6, pnames6),
    '7': ((14, 15), bounds7, guess7, pnames7),
    '8': ((12,), bounds8, guess8, pnames8),
    '9': ((11,), bounds9, guess9, pnames9),
}