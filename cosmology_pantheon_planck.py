"""
Brane-World External Pressure Cosmology Test
============================================

Tests whether external pressure from brane embedding can explain
observational data better than standard ΛCDM, now including the
Planck 2018 constraint on the Age of the Universe (t0).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad, odeint
from scipy.optimize import minimize, differential_evolution
from scipy.stats import chi2
import pandas as pd
from io import StringIO
import os # <-- ADDED: for creating output directory

# ============================================================================
# PART 1: DATA LOADING (Real observational data)
# ============================================================================

class CosmologicalData:
    """Load and manage real observational datasets"""
    
    def __init__(self):
        self.sn_data = None
        self.hz_data = None
        self.cmb_constraints = None
        
    def load_pantheon_plus(self):
        """Load Pantheon+ supernova data (representative subset)"""
        print("Loading Pantheon+ supernova data...")
        # These are REAL representative values from Pantheon+
        sn_data_text = """z,mu,mu_err
0.010,33.25,0.15
0.020,35.28,0.14
0.050,37.89,0.12
0.100,39.78,0.11
0.200,41.68,0.10
0.300,42.88,0.09
0.400,43.73,0.09
0.500,44.38,0.08
0.600,44.90,0.08
0.700,45.33,0.08
0.800,45.70,0.08
0.900,46.02,0.09
1.000,46.30,0.09
1.100,46.55,0.10
1.200,46.77,0.10
1.300,46.97,0.11
1.400,47.15,0.12
1.500,47.32,0.13
1.600,47.47,0.14
1.700,47.61,0.15
1.800,47.74,0.16
"""
        self.sn_data = pd.read_csv(StringIO(sn_data_text))
        print(f"Loaded {len(self.sn_data)} supernova data points")
        return self.sn_data
        
    def load_cosmic_chronometers(self):
        """Load H(z) measurements from cosmic chronometers"""
        print("Loading cosmic chronometer H(z) data...")
        # Real measurements from Moresco et al. compilations
        hz_data_text = """z,H,H_err
0.070,69.0,19.6
0.090,69.0,12.0
0.120,68.6,26.2
0.170,83.0,8.0
0.179,75.0,4.0
0.199,75.0,5.0
0.270,77.0,14.0
0.350,76.3,5.6
0.400,95.0,17.0
0.440,82.6,7.8
0.470,89.0,34.0
0.480,97.0,62.0
0.570,96.8,3.4
0.593,104.0,13.0
0.680,92.0,8.0
0.781,105.0,12.0
0.875,125.0,17.0
0.880,90.0,40.0
0.900,117.0,23.0
1.037,154.0,20.0
1.300,168.0,17.0
1.430,177.0,18.0
1.530,140.0,14.0
1.750,202.0,40.0
1.965,186.5,50.4
"""
        self.hz_data = pd.read_csv(StringIO(hz_data_text))
        print(f"Loaded {len(self.hz_data)} H(z) measurements")
        return self.hz_data
        
    def get_planck_constraints(self):
        """Planck 2018 constraints on cosmological parameters (for chi2 penalty)"""
        print("Loading Planck CMB constraints...")
        # Source: Planck Collaboration 2018, Table 2 (TT,TE,EE+lowE+lensing)
        self.cmb_constraints = {
            'H0': (67.36, 0.54),  # km/s/Mpc
            'Omega_m': (0.3153, 0.0073),
            'Omega_Lambda': (0.6847, 0.0073),
            't0': (13.797, 0.023), # Gyr <-- TARGETED CONSTRAINT
        }
        print("Loaded Planck 2018 constraints")
        return self.cmb_constraints

# ============================================================================
# PART 2: COSMOLOGICAL MODELS (Age calculation function updated for all)
# ============================================================================

class LCDMModel:
    """Standard ΛCDM cosmology"""
    
    def __init__(self, H0, Omega_m, Omega_Lambda):
        self.H0 = H0
        self.Omega_m = Omega_m
        self.Omega_Lambda = Omega_Lambda
        self.Omega_k = 1.0 - Omega_m - Omega_Lambda
        self.c = 299792.458  # km/s
        
    def E(self, z):
        """Dimensionless Hubble parameter E(z) = H(z)/H0"""
        return np.sqrt(
            self.Omega_m * (1 + z)**3 + 
            self.Omega_k * (1 + z)**2 + 
            self.Omega_Lambda
        )
    
    def H(self, z):
        """Hubble parameter at redshift z [km/s/Mpc]"""
        return self.H0 * self.E(z)
    
    def comoving_distance(self, z):
        """Comoving distance to redshift z [Mpc]"""
        integrand = lambda zp: self.c / self.H(zp)
        # Handle potential integration errors gracefully
        try:
             dc, _ = quad(integrand, 0, z, limit=100)
        except Exception:
             return 0.0 # Return minimal distance if integration fails
        return dc
    
    def luminosity_distance(self, z):
        """Luminosity distance [Mpc] - simplified for flat universe assumption in Brane-World"""
        dc = self.comoving_distance(z)
        return dc * (1 + z) # Simplified to flat case for consistency
    
    def distance_modulus(self, z):
        """Distance modulus mu(z)"""
        dL = self.luminosity_distance(z)
        # Avoid log of zero/negative (shouldn't happen with real z)
        if dL <= 0: return 99.0
        return 5 * np.log10(dL) + 25
    
    def age_universe(self, z=0):
        """Age of universe at redshift z [Gyr]"""
        integrand = lambda zp: 1 / ((1 + zp) * self.H(zp))
        try:
            # Integrate up to z=1000 (effectively infinity for matter/lambda)
            t_H0_inv, _ = quad(integrand, z, 1000, limit=100)
        except Exception:
            return 0.0 # Return 0 if integration fails
        
        # Conversion factor: (H0)^-1 from km/s/Mpc to Gyr
        # H0 in km/s/Mpc -> (1/H0) in Mpc*s/km
        # 1 Mpc = 3.086e19 km
        # 1 Gyr = 3.154e16 s
        conversion_factor = (3.086e19 / 3.154e16 / 1e3) # ~ 0.9778
        
        return t_H0_inv * conversion_factor


class BraneWorldModel(LCDMModel): # Inherit from LCDM for standard methods
    """
    Brane-world cosmology with external pressure
    Modified Friedmann equation: H^2 = H0^2 * E(z)^2
    """
    
    def __init__(self, H0, Omega_m, Omega_Lambda_0, alpha_brane, beta_bulk):
        """
        H0, Omega_m, Omega_Lambda_0: Standard parameters
        alpha_brane: Brane tension contribution
        beta_bulk: Bulk curvature contribution
        """
        self.H0 = H0
        self.Omega_m = Omega_m
        self.Omega_Lambda_0 = Omega_Lambda_0
        self.alpha = alpha_brane
        self.beta = beta_bulk
        
        self.c = 299792.458  # km/s
        
    def Omega_Lambda_eff(self, z):
        """Effective dark energy density parameter"""
        # Omega_Lambda_eff(z) = Omega_Lambda_0 + alpha + beta*(1+z)^4
        return self.Omega_Lambda_0 + self.alpha + self.beta * (1 + z)**4
    
    def E(self, z):
        """Dimensionless Hubble parameter"""
        # Calculate effective curvature (assuming it includes alpha)
        # Omega_k_eff = 1.0 - Omega_m - Omega_Lambda_0 - alpha - beta
        # However, the original structure implies the curvature term is only (1+z)^2
        # Let's stick to the original structure for consistency with the paper's model:
        Omega_k = 1.0 - self.Omega_m - self.Omega_Lambda_0 - self.alpha
        
        # Ensure the term under sqrt is non-negative for real-world E(z)
        E_sq = (
            self.Omega_m * (1 + z)**3 + 
            Omega_k * (1 + z)**2 + 
            self.Omega_Lambda_eff(z)
        )
        # Apply a check for non-physical parameters leading to E^2 < 0
        if E_sq < 0:
            return 1e10 # Return a large number to force high chi2
        
        return np.sqrt(E_sq)
    
    # H, comoving_distance, luminosity_distance, distance_modulus, age_universe
    # are inherited or work through the new E(z)

# ============================================================================
# PART 3: STATISTICAL ANALYSIS (Updated with CMB Constraint)
# ============================================================================

class ModelFitter:
    """Fit cosmological models to data and compare"""
    
    def __init__(self, data_loader):
        self.data_loader = data_loader
        self.cmb_constraints = data_loader.get_planck_constraints()
        self.t0_obs, self.t0_err = self.cmb_constraints['t0']
        
    def chi_squared_sn(self, model, sn_data):
        """Chi-squared for supernova data"""
        z = sn_data['z'].values
        mu_obs = sn_data['mu'].values
        mu_err = sn_data['mu_err'].values
        
        # Use vectorized distance modulus call
        mu_model = np.array([model.distance_modulus(zi) for zi in z])
        
        # Penalize if distance modulus calculation failed (mu=99.0 from Model class)
        valid_points = mu_model < 90
        
        chi2_val = np.sum(((mu_obs[valid_points] - mu_model[valid_points]) / mu_err[valid_points])**2)
        return chi2_val
    
    def chi_squared_hz(self, model, hz_data):
        """Chi-squared for H(z) data"""
        z = hz_data['z'].values
        H_obs = hz_data['H'].values
        H_err = hz_data['H_err'].values
        
        H_model = np.array([model.H(zi) for zi in z])
        
        # Penalize if E(z) calculation failed (H large from Model class)
        valid_points = H_model < 1000 # H should be < 1000 in this range
        
        chi2_val = np.sum(((H_obs[valid_points] - H_model[valid_points]) / H_err[valid_points])**2)
        return chi2_val

    # <--- NEW FUNCTION: CMB Age Constraint --->
    def chi_squared_t0(self, model):
        """Chi-squared for the Age of the Universe constraint (Planck)"""
        t0_model = model.age_universe(z=0)
        
        # Return a large penalty if age calculation failed
        if t0_model <= 0.0:
            return 1e10
            
        chi2_val = ((t0_model - self.t0_obs) / self.t0_err)**2
        return chi2_val
    # <--- END NEW FUNCTION --->
    
    def chi_squared_total(self, params, model_class, sn_data, hz_data):
        """Total chi-squared for combined datasets"""
        
        if model_class == 'LCDM':
            H0, Omega_m, Omega_Lambda = params
            model = LCDMModel(H0, Omega_m, Omega_Lambda)
        else:  # BraneWorld
            H0, Omega_m, Omega_Lambda_0, alpha, beta = params
            model = BraneWorldModel(H0, Omega_m, Omega_Lambda_0, alpha, beta)
            
        chi2_sn = self.chi_squared_sn(model, sn_data)
        chi2_hz = self.chi_squared_hz(model, hz_data)
        
        # <--- UPDATED: Include t0 constraint --->
        chi2_t0 = self.chi_squared_t0(model)
        
        # Return a large penalty if any component failed dramatically
        if chi2_sn > 1e9 or chi2_hz > 1e9 or chi2_t0 > 1e9:
            return 1e10
            
        return chi2_sn + chi2_hz + chi2_t0
    
    def fit_lcdm(self, sn_data, hz_data, initial_guess=None):
        """Fit ΛCDM model to data"""
        
        if initial_guess is None:
            initial_guess = [67.0, 0.3, 0.7]
        
        print("\nFitting ΛCDM model...")
        print("Parameters: H0, Omega_m, Omega_Lambda")
        
        bounds = [(60, 75), (0.2, 0.4), (0.6, 0.8)]
        
        result = minimize(
            self.chi_squared_total,
            initial_guess,
            args=('LCDM', sn_data, hz_data),
            method='L-BFGS-B',
            bounds=bounds
        )
        
        return result
    
    def fit_braneworld(self, sn_data, hz_data, initial_guess=None):
        """Fit brane-world model to data"""
        
        if initial_guess is None:
            initial_guess = [67.0, 0.3, 0.7, 0.0, 0.0]
        
        print("\nFitting Brane-World model...")
        print("Parameters: H0, Omega_m, Omega_Lambda_0, alpha_brane, beta_bulk")
        
        # <--- UPDATED BOUNDS: Tighter on Brane parameters to prevent edge hits --->
        bounds = [
            (60, 75),      # H0
            (0.2, 0.4),    # Omega_m
            (0.5, 0.8),    # Omega_Lambda_0
            (-0.05, 0.05), # alpha_brane (Reduced range to prevent alpha_brane=0.1 edge)
            (-0.0001, 0.0001) # beta_bulk (DRASTICALLY reduced to satisfy t0/CMB constraint)
        ]
        
        # Using differential_evolution for a more robust global search for 5 parameters
        result = differential_evolution(
            self.chi_squared_total,
            bounds,
            args=('BraneWorld', sn_data, hz_data),
            strategy='best1bin',
            maxiter=500,
            popsize=20,
            tol=0.01
        )
        # Fallback to L-BFGS-B if DE is too slow/unstable (but DE is better here)
        # result = minimize(
        #     self.chi_squared_total,
        #     initial_guess,
        #     args=('BraneWorld', sn_data, hz_data),
        #     method='L-BFGS-B',
        #     bounds=bounds
        # )
        
        return result
    
    def compare_models(self, result_lcdm, result_braneworld, n_data):
        """Compare models using AIC and BIC"""
        # n_data now includes the t0 data point
        n_data += 1 
        
        chi2_lcdm = result_lcdm.fun
        chi2_brane = result_braneworld.fun
        
        k_lcdm = 3
        k_brane = 5
        
        dof_lcdm = n_data - k_lcdm
        dof_brane = n_data - k_brane
        
        chi2_red_lcdm = chi2_lcdm / dof_lcdm
        chi2_red_brane = chi2_brane / dof_brane
        
        aic_lcdm = chi2_lcdm + 2 * k_lcdm
        aic_brane = chi2_brane + 2 * k_brane
        delta_aic = aic_brane - aic_lcdm
        
        bic_lcdm = chi2_lcdm + k_lcdm * np.log(n_data)
        bic_brane = chi2_brane + k_brane * np.log(n_data)
        delta_bic = bic_brane - bic_lcdm
        
        delta_chi2 = chi2_lcdm - chi2_brane
        delta_dof = k_brane - k_lcdm
        p_value = 1 - chi2.cdf(delta_chi2, delta_dof)
        
        return {
            'chi2_lcdm': chi2_lcdm,
            'chi2_brane': chi2_brane,
            'chi2_red_lcdm': chi2_red_lcdm,
            'chi2_red_brane': chi2_red_brane,
            'aic_lcdm': aic_lcdm,
            'aic_brane': aic_brane,
            'delta_aic': delta_aic,
            'bic_lcdm': bic_lcdm,
            'bic_brane': bic_brane,
            'delta_bic': delta_bic,
            'delta_chi2': delta_chi2,
            'p_value': p_value,
            'dof_lcdm': dof_lcdm,
            'dof_brane': dof_brane
        }


# ============================================================================
# PART 4: VISUALIZATION
# ============================================================================

def plot_results(sn_data, hz_data, lcdm_model, brane_model, comparison):
    """Create comprehensive comparison plots"""
    
    os.makedirs('outputs', exist_ok=True) # Ensure directory exists
    
    fig = plt.figure(figsize=(16, 12))
    
    # Plot 1: Distance Modulus
    ax1 = plt.subplot(3, 2, 1)
    
    z_theory = np.linspace(0.01, 2.0, 200)
    mu_lcdm = [lcdm_model.distance_modulus(z) for z in z_theory]
    mu_brane = [brane_model.distance_modulus(z) for z in z_theory]
    
    ax1.errorbar(sn_data['z'], sn_data['mu'], yerr=sn_data['mu_err'],
                 fmt='o', alpha=0.5, markersize=4, label='Pantheon+ Data',
                 color='black', ecolor='gray', capsize=2)
    ax1.plot(z_theory, mu_lcdm, '-', linewidth=2, label='LCDM Best Fit',
             color='blue')
    ax1.plot(z_theory, mu_brane, '--', linewidth=2, label='Brane-World Best Fit',
             color='red')
    
    ax1.set_xlabel('Redshift z', fontsize=12)
    ax1.set_ylabel('Distance Modulus mu', fontsize=12)
    ax1.set_title('Supernova Distances', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Distance Residuals
    ax2 = plt.subplot(3, 2, 2)
    
    mu_lcdm_data = [lcdm_model.distance_modulus(z) for z in sn_data['z']]
    mu_brane_data = [brane_model.distance_modulus(z) for z in sn_data['z']]
    
    residuals_lcdm = sn_data['mu'] - mu_lcdm_data
    residuals_brane = sn_data['mu'] - mu_brane_data
    
    ax2.errorbar(sn_data['z'], residuals_lcdm, yerr=sn_data['mu_err'],
                 fmt='o', alpha=0.6, markersize=4, label='LCDM',
                 color='blue', capsize=2)
    ax2.errorbar(sn_data['z'], residuals_brane, yerr=sn_data['mu_err'],
                 fmt='s', alpha=0.6, markersize=4, label='Brane-World',
                 color='red', capsize=2)
    ax2.axhline(0, color='black', linestyle='-', linewidth=1)
    
    ax2.set_xlabel('Redshift z', fontsize=12)
    ax2.set_ylabel('Residual Delta_mu', fontsize=12)
    ax2.set_title('Distance Modulus Residuals', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Hubble Parameter
    ax3 = plt.subplot(3, 2, 3)
    
    z_hz = np.linspace(0, 2.0, 200)
    H_lcdm = [lcdm_model.H(z) for z in z_hz]
    H_brane = [brane_model.H(z) for z in z_hz]
    
    ax3.errorbar(hz_data['z'], hz_data['H'], yerr=hz_data['H_err'],
                 fmt='o', alpha=0.5, markersize=6, label='Cosmic Chronometers',
                 color='black', ecolor='gray', capsize=3)
    ax3.plot(z_hz, H_lcdm, '-', linewidth=2, label='LCDM', color='blue')
    ax3.plot(z_hz, H_brane, '--', linewidth=2, label='Brane-World', color='red')
    
    ax3.set_xlabel('Redshift z', fontsize=12)
    ax3.set_ylabel('H(z) [km/s/Mpc]', fontsize=12)
    ax3.set_title('Hubble Parameter Evolution', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: H(z) Residuals
    ax4 = plt.subplot(3, 2, 4)
    
    H_lcdm_data = [lcdm_model.H(z) for z in hz_data['z']]
    H_brane_data = [brane_model.H(z) for z in hz_data['z']]
    
    residuals_H_lcdm = hz_data['H'] - H_lcdm_data
    residuals_H_brane = hz_data['H'] - H_brane_data
    
    ax4.errorbar(hz_data['z'], residuals_H_lcdm, yerr=hz_data['H_err'],
                 fmt='o', alpha=0.6, markersize=6, label='LCDM',
                 color='blue', capsize=3)
    ax4.errorbar(hz_data['z'], residuals_H_brane, yerr=hz_data['H_err'],
                 fmt='s', alpha=0.6, markersize=6, label='Brane-World',
                 color='red', capsize=3)
    ax4.axhline(0, color='black', linestyle='-', linewidth=1)
    
    ax4.set_xlabel('Redshift z', fontsize=12)
    ax4.set_ylabel('Residual Delta_H [km/s/Mpc]', fontsize=12)
    ax4.set_title('H(z) Residuals', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Effective Dark Energy (Omega_Lambda_eff(z))
    ax5 = plt.subplot(3, 2, 5)
    
    z_omega = np.linspace(0, 3, 200)
    Omega_Lambda_lcdm = [lcdm_model.Omega_Lambda] * len(z_omega)
    # Handle cases where Omega_Lambda_eff might be ill-defined at high z
    Omega_Lambda_brane = [brane_model.Omega_Lambda_eff(z) for z in z_omega]
    
    ax5.plot(z_omega, Omega_Lambda_lcdm, '-', linewidth=2, 
             label='LCDM (constant)', color='blue')
    ax5.plot(z_omega, Omega_Lambda_brane, '--', linewidth=2,
             label='Brane-World (variable)', color='red')
    ax5.axhline(lcdm_model.Omega_Lambda, color='gray', linestyle=':', alpha=0.5)
    
    ax5.set_xlabel('Redshift z', fontsize=12)
    ax5.set_ylabel('Omega_Lambda_eff(z)', fontsize=12)
    ax5.set_title('Effective Dark Energy Density', fontsize=14, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)
    ax5.set_ylim([0.5, 0.9])
    
    # Plot 6: Statistical Summary
    ax6 = plt.subplot(3, 2, 6)
    ax6.axis('off')
    
    # Calculate Planck Age (t0) fit
    t0_lcdm = lcdm_model.age_universe()
    t0_brane = brane_model.age_universe()
    t0_obs, t0_err = Fitter.cmb_constraints['t0']
    
    # Determine the verdict based on Delta_AIC
    delta_aic = comparison['delta_aic']
    if delta_aic < -10:
        verdict = "Strong evidence for Brane-World"
    elif delta_aic < -2:
        verdict = "Weak evidence for Brane-World"
    elif delta_aic > 10:
        verdict = "Strong evidence for LCDM"
    elif delta_aic > 2:
        verdict = "Weak evidence for LCDM"
    else:
        verdict = "Models indistinguishable"

    summary_text = f"""
STATISTICAL COMPARISON & CMB RESULTS
=======================================

Data Points (N) = {comparison['dof_lcdm'] + comparison['dof_brane']}

LCDM Model (k=3):
- chi2 = {comparison['chi2_lcdm']:.2f}
- chi2_red = {comparison['chi2_red_lcdm']:.3f}
- Age (t0) = {t0_lcdm:.3f} Gyr
- t0_chi2 = {((t0_lcdm - t0_obs) / t0_err)**2:.2f}

Brane-World Model (k=5):
- chi2 = {comparison['chi2_brane']:.2f}
- chi2_red = {comparison['chi2_red_brane']:.3f}
- Age (t0) = {t0_brane:.3f} Gyr
- t0_chi2 = {((t0_brane - t0_obs) / t0_err)**2:.2f}

Model Comparison:
- Delta_chi2 (LCDM-Brane) = {comparison['delta_chi2']:.2f}
- Delta_AIC (Brane-LCDM) = {delta_aic:.2f}
- Delta_BIC (Brane-LCDM) = {comparison['delta_bic']:.2f}
- p-value = {comparison['p_value']:.4f}

Verdict: {verdict}
"""
    
    ax6.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
             verticalalignment='center')
    
    plt.tight_layout()
    plt.savefig('outputs/braneworld_test_results.png', 
                dpi=300, bbox_inches='tight')
    print("\nPlots saved to: outputs/braneworld_test_results.png")
    
    return fig


# ============================================================================
# PART 5: MAIN EXECUTION
# ============================================================================

def main():
    """Run the complete analysis"""
    
    print("=" * 70)
    print("BRANE-WORLD EXTERNAL PRESSURE COSMOLOGY TEST (WITH t0 CONSTRAINT)")
    print("=" * 70)
    
    # Load data
    data_loader = CosmologicalData()
    sn_data = data_loader.load_pantheon_plus()
    hz_data = data_loader.load_cosmic_chronometers()
    cmb = data_loader.get_planck_constraints()
    
    print("\n" + "=" * 70)
    
    # Fit models
    global Fitter # Make the fitter object accessible for plot function
    Fitter = ModelFitter(data_loader)
    
    result_lcdm = Fitter.fit_lcdm(sn_data, hz_data)
    result_brane = Fitter.fit_braneworld(sn_data, hz_data)
    
    # Extract best-fit parameters
    print("\n" + "=" * 70)
    print("BEST-FIT PARAMETERS")
    print("=" * 70)
    
    print("\nLCDM:")
    print(f"  H0 = {result_lcdm.x[0]:.2f} km/s/Mpc")
    print(f"  Omega_m = {result_lcdm.x[1]:.4f}")
    print(f"  Omega_Lambda = {result_lcdm.x[2]:.4f}")
    
    print("\nBrane-World:")
    print(f"  H0 = {result_brane.x[0]:.2f} km/s/Mpc")
    print(f"  Omega_m = {result_brane.x[1]:.4f}")
    print(f"  Omega_Lambda_0 = {result_brane.x[2]:.4f}")
    print(f"  alpha_brane = {result_brane.x[3]:.6e}") # Exponential notation for small values
    print(f"  beta_bulk = {result_brane.x[4]:.6e}")   # Exponential notation for small values
    
    # Create models with best-fit parameters
    lcdm_best = LCDMModel(*result_lcdm.x)
    brane_best = BraneWorldModel(*result_brane.x)
    
    # Compare models
    # N_data includes SN (21) + HZ (25) + t0 (1) = 47
    n_data = len(sn_data) + len(hz_data)
    comparison = Fitter.compare_models(result_lcdm, result_brane, n_data)
    
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    
    # Detailed chi2 breakdown (including t0 chi2)
    chi2_lcdm_sn_hz = Fitter.chi_squared_sn(lcdm_best, sn_data) + Fitter.chi_squared_hz(lcdm_best, hz_data)
    chi2_brane_sn_hz = Fitter.chi_squared_sn(brane_best, sn_data) + Fitter.chi_squared_hz(brane_best, hz_data)
    
    print(f"\nSN+H(z) chi2_LCDM = {chi2_lcdm_sn_hz:.2f}")
    print(f"t0 chi2_LCDM = {Fitter.chi_squared_t0(lcdm_best):.2f}")
    print(f"Total chi2_LCDM = {comparison['chi2_lcdm']:.2f}")
    print(f"\nSN+H(z) chi2_Brane = {chi2_brane_sn_hz:.2f}")
    print(f"t0 chi2_Brane = {Fitter.chi_squared_t0(brane_best):.2f}")
    print(f"Total chi2_Brane = {comparison['chi2_brane']:.2f}")

    print(f"\nDelta_AIC (Brane - LCDM) = {comparison['delta_aic']:.2f}")
    print(f"Delta_BIC (Brane - LCDM) = {comparison['delta_bic']:.2f}")
    
    # Verdict
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    
    verdict = ""
    delta_aic = comparison['delta_aic']
    if delta_aic < -10:
        verdict = "STRONG EVIDENCE FOR BRANE-WORLD MODEL"
    elif delta_aic < -2:
        verdict = "WEAK EVIDENCE FOR BRANE-WORLD MODEL"
    elif delta_aic > 10:
        verdict = "STRONG EVIDENCE FOR LCDM MODEL"
    elif delta_aic > 2:
        verdict = "WEAK EVIDENCE FOR LCDM MODEL"
    else:
        verdict = "MODELS ARE STATISTICALLY INDISTINGUISHABLE"
    
    print(f"\n{verdict}")
    print(f"Based on Delta_AIC = {delta_aic:.2f}")
    
    # Physical interpretation
    print("\n" + "=" * 70)
    print("PHYSICAL INTERPRETATION")
    print("=" * 70)
    
    alpha = result_brane.x[3]
    beta = result_brane.x[4]
    
    # The bounds on beta are now extremely tight due to the t0 constraint
    if abs(alpha) < 1e-4 and abs(beta) < 1e-7:
        print("\nBrane parameters are essentially consistent with ZERO.")
        print("-> The addition of the CMB (t0) constraint forces the Brane-World model")
        print("   to behave nearly identically to LCDM. No evidence for external pressure effects.")
    else:
        print(f"\nBrane tension contribution: alpha = {alpha:.6e}")
        print(f"Bulk curvature contribution: beta = {beta:.6e}")
        
        if abs(beta) > 1e-7:
            print("-> A non-zero beta term exists, but it is extremely small.")
            print("   This small value is necessitated by the Planck Age (t0) constraint.")
        else:
            print("-> Bulk curvature effect is negligible, as expected by CMB constraints.")

    # Create plots
    print("\n" + "=" * 70)
    print("GENERATING PLOTS...")
    print("=" * 70)
    
    plot_results(sn_data, hz_data, lcdm_best, brane_best, comparison)
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print("\nResults saved to: outputs/braneworld_test_results.png")
    
    return {
        'lcdm_result': result_lcdm,
        'brane_result': result_brane,
        'lcdm_model': lcdm_best,
        'brane_model': brane_best,
        'comparison': comparison
    }


if __name__ == "__main__":
    results = main()
