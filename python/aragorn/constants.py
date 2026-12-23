"""
Physical and astronomical constants strictly in CGS units.

All values are plain Python ``float`` scalars (CODATA 2018 / IAU 2015) so XLA
constant-folds them into compiled kernels with zero runtime memory traffic.
External unit conversions (Angstrom, eV, days, M_sun) happen only
at I/O boundaries.
"""

# Fundamental constants (CGS)
C_LIGHT: float = 2.99792458e10          # speed of light [cm s^-1]
H_PLANCK: float = 6.62607015e-27        # Planck constant [erg s]
K_BOLTZ: float = 1.380649e-16           # Boltzmann constant [erg K^-1]
M_ELECTRON: float = 9.1093837015e-28    # electron mass [g]
M_PROTON: float = 1.67262192369e-24     # proton mass [g]
AMU: float = 1.66053906660e-24          # atomic mass unit [g]
E_CHARGE_ESU: float = 4.80320471257e-10 # elementary charge [statC = erg^(1/2) cm^(1/2)]
SIGMA_SB: float = 5.670374419e-5        # Stefan-Boltzmann constant [erg cm^-2 s^-1 K^-4]
SIGMA_THOMSON: float = 6.6524587321e-25 # Thomson cross section [cm^2]

# Unit conversion factors to CGS (use at I/O boundaries only)
EV_TO_ERG: float = 1.602176634e-12      # [erg eV^-1]
ANGSTROM_TO_CM: float = 1.0e-8          # [cm A^-1]
MICRON_TO_CM: float = 1.0e-4            # [cm um^-1]
KM_TO_CM: float = 1.0e5                 # [cm km^-1]
DAY_TO_S: float = 86400.0               # [s day^-1]
M_SUN: float = 1.988409870698051e33     # solar mass [g]
L_SUN: float = 3.828e33                 # nominal solar luminosity [erg s^-1]
PC_TO_CM: float = 3.0856775814913673e18 # parsec [cm]
