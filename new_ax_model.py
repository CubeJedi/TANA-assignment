import numpy as np
import astropy
from astropy.units import pc, Msun, kpc
import galpy
from galpy.util import conversion
from galpy import potential
from scipy import special
from scipy.integrate import quad


def integrand(t, a, b):
    return t**(-a) * np.sqrt(t-1) * np.exp(-b*t)


'''
def integral_numerical(x, a, b):
    if np.array(x).shape == ():
        return quad(lambda t: integrand(t, a, b), 0.0, x)[0]
    I = np.zeros(x.shape)
    for i, xi in enumerate(x):
        I[i] += quad(lambda t: integrand(t, a, b), 0.0, xi)[0]
    return I
'''

def integral_numerical(x, a=0.0, b=0.0):
    if np.array(x).shape == ():
        return quad(lambda t: integrand(t, a, b), 1.0, x)[0]
    I = np.zeros(x.shape)
    for i, xi in enumerate(x):
        I[i] += quad(lambda t: integrand(t, a, b), 1.0, xi)[0]
    return I


class PLESpheroidalPotential(potential.EllipsoidalPotential.EllipsoidalPotential):
    def __init__(
        self,
        amp=1.0,
        eps=1.0,
        alpha=1.0,
        c=1.0,
        zvec=None,
        pa=None,
        glorder=50,
        normalize=False,
        ro=None,
        vo=None,
    ):
        """
        Initialize a perfect ellipsoid potential.

        Parameters
        ----------
        amp : float or Quantity, optional
            Amplitude to be applied to the potential (default: 1); must be a Quantity with units of density.
        eps : float, optional
            stretching parameter along z-axis.
        alpha : float, optional
            Exponent of power law.
        b : float, optional
            Scale length of power law.
        c : float, optional
            Scale length of exponential.
        zvec : numpy.ndarray, optional
            If set, a unit vector that corresponds to the z axis.
        pa : float or Quantity, optional
            If set, the position angle of the x axis (rad or Quantity).
        glorder : int, optional
            If set, compute the relevant force and potential integrals with Gaussian quadrature of this order.
        ro : float, optional
            Distance scale for translation into internal units (default from configuration file).
        vo : float, optional
            Velocity scale for translation into internal units (default from configuration file).
        """
        galpy.potential.EllipsoidalPotential.EllipsoidalPotential.__init__(
            self,
            amp=amp,
            b=1.0,
            c=1/eps,
            zvec=zvec,
            pa=pa,
            glorder=glorder,
            ro=ro,
            vo=vo,
            amp_units='density',
        )
        c = conversion.parse_length(c, ro=self._ro)
        self._c = c
        self._c2 = self._c**2
        self._scale = self._c
        #amp = conversion.parse_dens(amp, ro=self._ro, vo=self._vo)
        #self.amp = amp
        self._eps = eps
        self._eps2 = self._eps**2
        self._alpha = alpha
        if normalize or (
            isinstance(normalize, (int, float)) and not isinstance(normalize, bool)
        ):  # pragma: no cover
            self.normalize(normalize)
        self.hasC = not self._glorder is None
        self.hasC_dxdv = self.hasC and self._aligned
        # full 3D Hessian (R2deriv/z2deriv/Rzderiv/phi2deriv/Rphideriv/zphideriv)
        # in C via the EllipsoidalPotential GL angle integral; only in the aligned
        # frame (the Python 2nd-deriv reference is implemented for aligned only)
        self.hasC_dxdv3d = self.hasC_dxdv
        self.hasC_dens = self.hasC  # works if mdens is defined, necessary for hasC
        return None

    
    def _psi(self, m):
        """\\psi(m) = -\\int_m^\\infty d m^2 \rho(m^2)"""
        # minus sign in factor yes or no?
        factor = -self._c**(2-self._alpha)
        regular_Gamma = special.gamma((2-self._alpha)/2)
        t0 = m**2/self._c2
        reg_in_u_Gamma = special.gammaincc((2-self._alpha)/2, t0)
        return factor * regular_Gamma*reg_in_u_Gamma

    
    def _mdens(self, m):
        """density as a function of m"""
        power_part = m**(-self._alpha)
        exp_part = np.exp(-m**2/self._c2)
        return power_part*exp_part


    def _mdens_deriv(self, m):
        """Derivative of the density as a function of m"""
        return -np.exp(-m**2/self._c2) * (self._alpha*m**(-self._alpha-1) + 2*m**(1-self._alpha)/self._c2)


    def _mass(self, R=0.0, z=0.0, t=0.0):
        """the mass enclosed either within a spherical shell 
        with radius R or in the slab <R and between -z and z
        """
        R_ = conversion.parse_length(R, ro=self._ro)
        z_ = conversion.parse_length(z, ro=self._ro)
        factor = 2*np.pi/self._eps * self._c**(3-self._alpha)
        m2_ = R_**2 + self._eps2 * z_**2
        t0 = m2_/self._c2
        t1 = m2_/R_**2
        t2 = R_**2/self._c2
        G = special.gamma((3-self._alpha)/2)
        if np.array(m2_).shape == ():
            P = special.gammainc((3-self._alpha)/2, t2)
            Q = special.gammaincc((3-self._alpha)/2, t0)
            term1 = G*(1-P-Q)
            I = integral_numerical(t1, a=self._alpha/2, b=t2)
            print(I, type(I))
            f = t2**((3-self._alpha)/2)
            print(f, type(f))
            term2 = f*I
            return factor * (term1 - term2)
        P = np.zeros(m2_.shape)
        Q = np.zeros(m2_.shape)
        I = np.zeros(m2_.shape)
        for i, m2 in enumerate(m2_):
            P[i] += special.gammainc((3-self._alpha)/2, t2[i])
            Q[i] += special.gammaincc((3-self._alpha)/2, t0[i])
            I[i] += integral_numerical(t1[i], a=self._alpha/2, b=t2[i])
        term1 = G*(1-P-Q)
        f = t2**((3-self._alpha)/2)
        term2 = f*I
        encl_mass = factor * (term1 - term2)
        condition = (R_ == 0.0) | (z_ == 0.0)
        print(f'condition = {condition}')
        encl_mass = np.where(condition, 0.0, encl_mass)
        return encl_mass