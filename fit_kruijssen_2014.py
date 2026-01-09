# fit kruijssen 2014

### --- was angepasst werden muss --- ###
###
### --- Peak Condition plus Plot title 
### --- Faktor in Function call 
### --- Speicherort und Name
###

#
#------------------------------------------------------------Import------------------------------------------------------------------#
#

import numpy as np  
import h5py  
import matplotlib.pyplot as plt
import scipy.constants as const
import flash_amr_tools
from scipy.ndimage import  convolve
from matplotlib.lines import Line2D
from scipy.signal import fftconvolve
import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
import os, glob
from astropy.io import fits
import matplotlib.ticker as ticker
from itertools import product
import time
from scipy.spatial import cKDTree

#
#------------------------------------------------------------Define functions------------------------------------------------------------------#
#

# CO Map in M/pc**2
def h2_map_fun(co_data):

    cube = co_data[0].data.T    # NumPy array with data
    header = co_data[0].header  # FITS header with metadata 
    cdelt3 = header["CDELT3"]

    # integrated co-intensity in K km/s
    ico = np.sum(cube, axis = 2) * abs(cdelt3)*1e-3

    # formula from Schruba paper - mass of h2 in M / pc^2
    cdens_h2 = 4.4 * ico

    if np.max(cdens_h2) ==0:
        return cdens_h2

    return cdens_h2

# ha map SFR in M/(yr, pc^2), empirical method
def halpha_fun(n_e, n_ha, n_hp):

    # in SI units but it will cancel each other out

    k_B = const.Boltzmann
    e = const.eV
    constant = 1.3e-17 / (4 * np.pi)

    gamma_low = 0.35 - 2.62e-7 * temp - 8.85e-11 * temp**2 + 6.19e-15 * temp**3
    gamma_high = 0.276 + 4.99e-6 * temp - 8.85e-12 * temp**2 + 7.18e-18 * temp**3

    em_r = 2.82e-26 * (temp/1e4)**(-0.942 - 0.031 * np.log((temp/1e4))) * n_e * n_hp

    em_c = np.zeros_like(temp)

    mask1 = (4000 <= temp) & (temp <= 250000)

    em_c[mask1] = constant * (gamma_low[mask1]/np.sqrt(temp[mask1])) * np.exp((-12.1 * e) / (k_B * temp[mask1])) *n_e[mask1] * n_ha[mask1]

    mask2 = (25000 < temp) & (temp <= 500000)

    em_c[mask2] = constant * (gamma_high[mask2] / np.sqrt(temp[mask2])) * np.exp((-12.1 * e) / (k_B * temp[mask2])) *n_e[mask2] * n_ha[mask2]

    em = em_c + em_r

    # emissivity in erg/s/cm^2
    cdens = 4*np.pi*1.27*flash_amr_tools.get_cdens(em, axis=2, ref_lvl=ref_lvl, bbox=bbox, bsize=bsize, brefs=brefs, bns=bns)

    return cdens

def h2_peak_search_fun(dx1, factorh2, filterh2, cdens_h2, label):
    size = 2*dx1 + 1
    center = size // 2  
    Y, X = np.ogrid[:size, :size] 
    dist = np.sqrt((X - center)**2 + (Y - center)**2)  
    kernel = (dist <= dx1).astype(float)
    kernel_norm = kernel / kernel.sum() 

    mean_h2 = convolve(cdens_h2, kernel_norm, mode='constant', cval=0.0)
    mean_sq_h2 = convolve(cdens_h2**2, kernel_norm, mode='constant', cval=0.0)
    var_h2 = mean_sq_h2 - mean_h2**2
    var_h2 = np.clip(var_h2, 0, None)
    std_h2 = np.sqrt(var_h2)

    h2_peaks = np.copy(cdens_h2)
    h2_peaks[cdens_h2 <= (mean_h2 + factorh2 * std_h2)] = 0
    h2_peaks[cdens_h2 < filterh2] = 0

    return h2_peaks

def ha_peak_search_fun(dx, factorha, filterha, SFR):
  
    size = 2*dx +1
    center = size // 2  
    Y, X = np.ogrid[:size, :size] 
    dist = np.sqrt((X - center)**2 + (Y - center)**2)  
    kernel = (dist <= dx).astype(float)
    kernel_norm = kernel / kernel.sum()

    # calculating ha peaks
    
    mean_ha = convolve(SFR, kernel_norm, mode='constant', cval=0.0)
    mean_sq_ha = convolve(SFR**2, kernel_norm, mode='constant', cval=0.0)
    var_ha = mean_sq_ha - mean_ha**2
    var_ha = np.clip(var_ha, 0, None)
    std_ha = np.sqrt(var_ha)

    # condition from Schruba paper 
    ha_peaks = np.copy(SFR)
    # store CO value in array
    #ha_peaks[SFR <= (mean_ha + factorha * std_ha)] = 0
    
    # condition from Schruba paper
    ha_peaks[ha_peaks < filterha/1e6] = 0

    return ha_peaks

def t_dep_fun(dx1, pix_ar_pc, SFR, h2_peaks, ha_peaks, cdens_h2):
    # pix_ar_pc = pix_size_pc**2 # in pc^2

    mask3 = ha_peaks != 0  
    mask4 = h2_peaks != 0

    size = 2*dx1 +1
    center = size // 2  
    Y, X = np.ogrid[:size, :size] 

    dist = np.sqrt((X - center)**2 + (Y - center)**2)  
    kernel = (dist <= dx1).astype(float)

    tot_pix_ar = kernel.sum() * pix_ar_pc

    mask3 = ha_peaks != 0  
    mask4 = h2_peaks != 0

    mean_h2 = fftconvolve(cdens_h2, kernel/kernel.sum(), mode='same')
    mean_ha = fftconvolve(SFR, kernel/kernel.sum(), mode='same')

    t_dep_ha = mean_h2[mask3] / mean_ha[mask3]
    t_dep_h2 = mean_h2[mask4] / mean_ha[mask4]

    mean_t_dep_ha = np.mean(t_dep_ha)
    mean_t_dep_h2 = np.mean(t_dep_h2)

    std_t_dep_ha = np.std(t_dep_ha)
    std_t_dep_h2 = np.std(t_dep_h2)

    return mean_t_dep_ha, std_t_dep_ha, mean_t_dep_h2, std_t_dep_h2, tot_pix_ar

def save_image(filename):
    
        # PdfPages is a wrapper around pdf 
    # file so there is no clash and create
    # files with no error.
    p = PdfPages(filename)
    
    # get_fignums Return list of existing 
    # figure numbers
    fig_nums = plt.get_fignums()  
    figs = [plt.figure(n) for n in fig_nums]
    
    # iterating over the numbers in list
    for fig in figs: 
      
        # and saving the files
        fig.savefig(p, format='pdf') 
    
    # close the object
    p.close()

#
#--------------------------------------------------------------Get Data----------------------------------------------------------------------#
#

mpl.rcParams['font.family'] = 'serif'
plt.rcParams.update({'font.size': 12})

path = os.path.expanduser('/media/coors/9e3e0c25-a1b9-4a8c-bb31-d6571c63d41a/Alice/sim_data/RSN-6C/radmc')

emp_list = sorted(glob.glob(os.path.join(path,'DwarfGal_hdf5_plt_cnt_*')))

co_list = sorted(glob.glob(os.path.join(path,'image_vel_KSter_*.fits')))

for j in range(len(emp_list)):

    co_file = co_list[j]
    emp_file = emp_list[j]

    #---------------------------------------------------------------FLASH--------------------------------------------------------------------------#

    filename = emp_file

    blist, brefs, bns = flash_amr_tools.get_true_blocks(filename)
    pf = h5py.File(filename, "r")
    dens = pf["dens"][()][blist] 
    temp = pf["temp"][()][blist]
    ihp = pf["ihp "][()][blist]
    iha = pf["iha "][()][blist]
    icp = pf["icp "][()][blist]
    ih2 = pf["ih2 "][()][blist]
    ref_lvl = pf["refine level"][()][blist]
    bbox = pf["bounding box"][()][blist]
    bsize = pf["block size"][()][blist]
    sinklist = pf["sinkList"][()]
    pf.close()

    sinklist_ = sinklist.reshape(100,88)
    x_sink = sinklist_[:,0] *const.centi / const.parsec * 1e-3
    y_sink = sinklist_[:,1]*const.centi / const.parsec * 1e-3

    axis_len_cm = bbox[-1,:,1][0]
    arr_x, arr_y, arr_z = np.asarray(bns) * 8 * 2**(brefs[0] - brefs[1])
    axis_len_pc = axis_len_cm *const.centi/const.parsec
    pix_ar_pc = ((axis_len_cm*2/arr_x)*(const.centi/const.parsec))**2
    pix_ar_cm = (axis_len_cm*2/arr_x)**2

    # in gram 
    mhp = const.m_p*1e3
    mha = (const.m_p + const.m_e)*1e3
    mcp = (12*const.u - const.m_e)*1e3

    n_cp = (dens * icp) / mcp
    n_hp = (dens * ihp) / mhp 
    n_ha = (dens * iha) / mha
    n_e = n_hp + n_cp

    #----------------------------------------------------------------------------------RADMC----------------------------------------------------------------------#

    co_data = fits.open(co_file)

    cdens_h2 = h2_map_fun(co_data)

    #--------------------------------------------------------------------------Calc-----------------------------------------------------------------------#

    h2_peaks = h2_peak_search_fun(dx1=5, factorh2=3, filterh2 = 1e-6, cdens_h2=cdens_h2, label='CO')


    #------------------------------------------------------formula from SILCC paper (empirical method)---------------------------------------------------------------------#
    halpha = halpha_fun(n_e, n_ha, n_hp)
    SFR_emp =  halpha * pix_ar_cm * 5.3e-42 / pix_ar_pc
    ha_peaks_emp = ha_peak_search_fun(dx=5, factorha=3, filterha=0.1, SFR=SFR_emp)

    ha_peak_coords = np.column_stack(np.nonzero(ha_peaks_emp))
    h2_peak_coords = np.column_stack(np.nonzero(h2_peaks))

    result = beta_fun(
        h2_peak_coords=h2_peak_coords,
        ha_peak_coords=ha_peak_coords,
        radius=5,
        h2_flux_map=cdens_h2,
        ha_flux_map=SFR_emp
    )

    print("Mean SFR flux (isolated Ha):", np.mean(result['isolated_ha_flux']))
    print("Mean SFR flux (non-isolated Ha):", np.mean(result['nonisolated_ha_flux']))
    print("Mean H2 flux (isolated):", np.mean(result['isolated_h2_flux']))
    print("Mean H2 flux (non-isolated):", np.mean(result['nonisolated_h2_flux']))

    flux_array = np.array([np.mean(result['isolated_ha_flux']), np.mean(result['nonisolated_ha_flux']), np.mean(result['isolated_h2_flux']), np.mean(result['nonisolated_h2_flux'])])

    np.save(f'flux_{indices[j]}.npy', flux_array)

tdep_total_emp = np.sum(cdens_h2)/np.sum(SFR_emp)

mean_t_dep_arr_emp = np.array([t_dep_fun(dx1, pix_ar_pc=pix_ar_pc, SFR=SFR_emp, h2_peaks=h2_peaks, ha_peaks=ha_peaks_emp, cdens_h2=cdens_h2) for dx1 in dx_array])
t_dep_ha_emp, std_ha_emp, t_dep_h2_emp, std_h2_emp, apertures = mean_t_dep_arr_emp.T

#----------------------------------------------------beta----------------------------------------

def flux_fun(map_, peak_coords, radius):
    fluxes = []
    ny, nx = map_.shape
    yy, xx = np.indices((ny, nx))
    
    for y0, x0 in peak_coords:
        mask = (xx - x0)**2 + (yy - y0)**2 <= radius**2
        flux = np.sum(map_[mask])
        fluxes.append(flux)
    
    return np.array(fluxes)

def beta_fun(h2_peak_coords, ha_peak_coords, radius, h2_flux_map, ha_flux_map):

    tree_h2 = cKDTree(h2_peak_coords)
    tree_ha = cKDTree(ha_peak_coords)

    h2_has_ha = tree_ha.query_ball_point(h2_peak_coords, radius)
    ha_has_h2 = tree_h2.query_ball_point(ha_peak_coords, radius)

    isolated_h2 = h2_peak_coords[np.array([len(h) == 0 for h in h2_has_ha], dtype=bool)]
    isolated_ha = ha_peak_coords[np.array([len(h) == 0 for h in ha_has_h2], dtype=bool)]
    non_isolated_h2 = h2_peak_coords[np.array([len(h) > 0 for h in h2_has_ha], dtype=bool)]
    non_isolated_ha = ha_peak_coords[np.array([len(h) > 0 for h in ha_has_h2], dtype=bool)]

    sfr_flux_isolated_ha = flux_fun(ha_flux_map, isolated_ha, radius)
    sfr_flux_nonisolated_ha = flux_fun(ha_flux_map, non_isolated_ha, radius)

    h2_flux_isolated = flux_fun(h2_flux_map, isolated_h2, radius)
    h2_flux_nonisolated = flux_fun(h2_flux_map, non_isolated_h2, radius)

    return {
        'isolated_ha_flux': sfr_flux_isolated_ha,
        'nonisolated_ha_flux': sfr_flux_nonisolated_ha,
        'isolated_h2_flux': h2_flux_isolated,
        'nonisolated_h2_flux': h2_flux_nonisolated,
        'isolated_ha_coords': isolated_ha,
        'nonisolated_ha_coords': non_isolated_ha,
        'isolated_h2_coords': isolated_h2,
        'nonisolated_h2_coords': non_isolated_h2,
    }

ha_peak_coords = np.column_stack(np.nonzero(ha_peaks_emp))
h2_peak_coords = np.column_stack(np.nonzero(h2_peaks))

result = beta_fun(
    h2_peak_coords=h2_peak_coords,
    ha_peak_coords=ha_peak_coords,
    radius=5,
    h2_flux_map=cdens_h2,
    ha_flux_map=SFR_emp
)

print("Mean SFR flux (isolated Ha):", np.mean(result['isolated_ha_flux']))
print("Mean SFR flux (non-isolated Ha):", np.mean(result['nonisolated_ha_flux']))
print("Mean H2 flux (isolated):", np.mean(result['isolated_h2_flux']))
print("Mean H2 flux (non-isolated):", np.mean(result['nonisolated_h2_flux']))

flux_array = np.array([np.mean(result['isolated_ha_flux']), np.mean(result['nonisolated_ha_flux']), np.mean(result['isolated_h2_flux']), np.mean(result['nonisolated_h2_flux'])])

np.save(f'flux_{indices[i]}.npy', flux_array)

flux_array = np.load('flux_57.npy')

beta_s = flux_array[1]/flux_array[0]
beta_g = flux_array[3]/flux_array[2]

beta_g = np.mean(result['nonisolated_h2_flux'])/ np.mean(result['isolated_h2_flux'])
beta_s = np.mean(result['nonisolated_ha_flux'])/ np.mean(result['isolated_ha_flux'])

#---------------------------------------------------------grid fit


def tf_model(aperture, t_gas, t_over, lam, t_star):
    t_tot = t_gas + t_star - t_over
    log_gas_model = np.log10((1 + (t_gas / t_tot) * (aperture / lam)**2) / \
    (beta_s * (t_over / t_star) * (1 + (beta_s - 1) * (t_over / t_star))**(-1) + (t_gas / t_tot) * (aperture / lam)**2))
    log_star_model = np.log10((beta_g * (t_over / t_gas) * (1 + (beta_g - 1) * (t_over / t_gas))**(-1)+ (t_star / t_tot) * (aperture / lam)**2) / \
                             (1 + (t_star / t_tot) * (aperture / lam)**2))
    return log_gas_model, log_star_model

def chi_squared(params):
    t_gas, t_over, lam, t_star = params
    gas_model, star_model = tf_model(diameter[a:b+1], t_gas, t_over, lam, t_star)
    chi2 = np.sum((np.log10(t_dep_h2_emp/tdep_total_emp)[a:b+1] - gas_model) ** 2 + \
                  (np.log10(t_dep_ha_emp/tdep_total_emp)[a:b+1] - star_model) ** 2)
    return chi2

def grid_search(t_gas_range, t_over_range, lam_range, fixed_t_star):
    best_params = None
    best_chi2 = np.inf
    for params in product(t_gas_range, t_over_range, lam_range):
        t_gas, t_over, lam = params
        chi2 = chi_squared((t_gas, t_over, lam, fixed_t_star))
        if chi2 < best_chi2:
            best_chi2 = chi2
            best_params = (t_gas, t_over, lam, fixed_t_star)
    return best_params, best_chi2

n_t_gas = 100
n_t_over = 101
n_lam = 281

t_gas_range = np.linspace(1e6, 100e6, n_t_gas)
t_over_range = np.linspace(0, 100e6, n_t_over)
lam_range = np.linspace(100, 1500, n_lam)
t_star = 9.81e6

for i in range(1,len(indices)):

    flux_array = np.load(f'flux_{indices[i]}.npy')
    beta_g = flux_array[3] / flux_array[2]
    beta_s = flux_array[1] / flux_array[0]

    mean_t_dep_arr_emp = np.load(f"tdep_{indices[i]}.npy")
    t_dep_ha_emp, std_ha_emp, t_dep_h2_emp, std_h2_emp, apertures = mean_t_dep_arr_emp.T
    tdep_total_emp = t_dep_h2_emp[-1]

    ts = time.time()

    fig, ax = plt.subplots(figsize=(5, 5))

    fit_props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='silver')

    grid_best_params, grid_best_chi2 = grid_search(t_gas_range, t_over_range, lam_range, t_star)
    t_gas_best, t_over_best, lam_best, t_star_best = grid_best_params

    num_data = b+1-a
    num_free = 3

    fit_text = '\n'.join((
        r'$\mathrm{t}_\mathrm{gas}=%.2f$ Myr' % (t_gas_best * 1e-6),
        r'$\mathrm{t}_\mathrm{over}=%.2f$ Myr' % (t_over_best * 1e-6),
        r'$\lambda=%.2f$ pc' % lam_best,
        r'$\chi^2=%.2f$' % grid_best_chi2,
        r'$\chi^2_\mathrm{red}=%.2f$' % (grid_best_chi2 / (num_data * 2 - num_free))
    ))

    log_gas_fit, log_star_fit = tf_model(diameter[a:b+1], *grid_best_params)

    ax.vlines(diameter[b], -4, 4, linestyles='--', color='grey', label='Fit Area', zorder=0)
    ax.vlines(diameter[a], -4, 4, linestyles='--', color='grey',zorder=0)

    ax.scatter(diameter, np.log10(t_dep_h2_emp / tdep_total_emp), color='red', label='CO Data', s=10)
    ax.scatter(diameter, np.log10(t_dep_ha_emp / tdep_total_emp), color='blue', label=r'H$\alpha$ Data', s=10)
    ax.plot(diameter[a:b+1], log_gas_fit, color='red', label='CO Fit',linestyle='--')
    ax.plot(diameter[a:b+1], log_star_fit, color='blue', label=r'H$\alpha$ Fit', linestyle='--')

    ax.text(0.98, 0.98, fit_text, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='right', bbox=fit_props)
    ax.text(0.02, 0.98, 'RSN-4C at t = 81 Myr', transform=ax.transAxes,
            verticalalignment='top', bbox=fit_props)
    ax.text(0.02, 0.05, 'Kruijssen and Longmore', transform=ax.transAxes,
            verticalalignment='top', bbox=fit_props)

    ax.set_xlim(100, 2500)
    ax.set_xscale('log')
    ax.set_xlabel("Aperture Diameter [pc]")
    ax.set_ylabel(r"log $\tau_\mathrm{dep}'$")

    ax.grid(True)
    ax.tick_params(direction='in', which='both', axis='both',bottom=True, top=True, left=True, right=True)
    ax.legend(loc='lower right', edgecolor='silver',bbox_to_anchor=(0.99, 0.01),borderaxespad=0)
    plt.tight_layout()
    fig.savefig(f'4c_krui_{indices[i]}_long.pdf', dpi=300, bbox_inches='tight', pad_inches=0.05)

    te = time.time()
    print(f"t = {te - ts:.2f} s for timestep {indices[i]}")
