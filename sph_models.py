import numpy as np
import astropy.units
from astropy.units import pc, Msun, kpc

def burkert_density(r, b, amp_rho):
    return amp_rho / (1+r/b)/(1+(r/b)**2)


def double_power_law_density(r, alfa, beta, b, amp_M):
    return amp_M/(4 * np.pi * b**3) /((r/b)**alfa*(1+r/b)**(beta-alfa))


def cored_dehnen_density(r, b, amp_M):
    return amp_M/(12 * np.pi * b**3) / (1+r/b)**4


def dehnen_density(r, alfa, b, amp_M):
    return amp_M * (3-alfa)/(4*np.pi * b**3)/((r/b)**alfa * (1+r/b)**(4-alfa))


def einasto_density(r, alfa, b, amp_rho):
    return amp_rho * np.exp(-(r/b)**(1/alfa))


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
    

def power_law_density(r, alfa, b, amp_M):
    return amp_M/b**3 * (b/r)**alfa


def power_law_exp_density(r, alfa, b, c, amp_rho):
    return amp_rho * (b/r)**alfa * np.exp(-(r/c)**2)


def pseudo_isothermal_density(r, b, amp_M):
    return amp_M/(4*np.pi*b**3) / (1+(r/b)**2)


def trunc_hernquist_density(r, alfa, b, c, amp_M):
    return amp_M/(4*np.pi*b**3)/(r/b)/(1+r/b)**3*(c**2/(r**2+c**2))**alfa


def trunc_NFW_density(r, alfa, b, c, amp_M):
    return amp_M/(4*np.pi*b**3)/(r/b)/(1+r/b)**2*(c**2/(r**2+c**2))**alfa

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

alfa_min, alfa_max = 1e-4, 1e4
beta_min, beta_max = 1e-4, 1e4
b_min, b_max = 1e1, 3e5 # in pc
c_min, c_max = 1e1, 3e5 # in pc
amp_M_min, amp_M_max = 0., np.inf
amp_rho_min, amp_rho_max = 0., np.inf

alfa_guess = 2.6
beta_guess = 15.4
b_guess = 2e3
c_guess = (80.*kpc).to_value(pc)
amp_M_guess = 1.5e11
amp_rho_guess = 1e-1

bounds1 = (
    [b_min, amp_M_min], [b_max, amp_M_max]
)

bounds2 = (
    [b_min, amp_rho_min], [b_max, amp_rho_max]
)

bounds3 = (
    [alfa_min, beta_min, b_min, amp_M_min],
    [alfa_max, beta_max, b_max, amp_M_max]
)

bounds4 = (
    [alfa_min, b_min, amp_M_min],
    [alfa_max, b_max, amp_M_max]
)

bounds5 = (
    [alfa_min, b_min, amp_rho_min],
    [alfa_max, b_max, amp_rho_max]
)

bounds6 = (
    [b_min, c_min, amp_rho_min],
    [b_max, c_max, amp_rho_max]
)

bounds7 = (
    [alfa_min, b_min, c_min, amp_M_min],
    [alfa_max, b_max, c_max, amp_M_max]
)

bounds8 = (
    [alfa_min, b_min, c_min, amp_rho_min],
    [alfa_max, b_max, c_max, amp_rho_max]
)

guess1 = (b_guess, amp_M_guess)
guess2 = (b_guess, amp_rho_guess)

guess3 = (alfa_guess, beta_guess, b_guess, amp_M_guess)

guess4 = (alfa_guess, b_guess, amp_M_guess)
guess5 = (alfa_guess, b_guess, amp_rho_guess)

guess6 = (b_guess, c_guess, amp_rho_guess)

guess7 = (alfa_guess, b_guess, c_guess, amp_M_guess)
guess8 = (alfa_guess, b_guess, c_guess, amp_rho_guess)

pnames1 = ('b', 'M')
pnames2 = ('b', 'rho')
pnames3 = ('alfa', 'beta', 'b', 'M')
pnames4 = ('alfa', 'b', 'M')
pnames5 = ('alfa', 'b', 'rho')
pnames6 = ('b', 'c', 'rho')
pnames7 = ('alfa', 'b', 'c', 'M')
pnames8 = ('alfa', 'b', 'c', 'rho')

categories = {
    '1': ((2, 6, 8, 9, 10, 13), bounds1, guess1, pnames1),
    '2': ((0, 7), bounds2, guess2, pnames2),
    '3': ((1,), bounds3, guess3, pnames3),
    '4': ((3, 11), bounds4, guess4, pnames4),
    '5': ((4,), bounds5, guess5, pnames5),
    '6': ((5,), bounds6, guess6, pnames6),
    '7': ((14, 15), bounds7, guess7, pnames7),
    '8': ((12,), bounds8, guess8, pnames8)
}