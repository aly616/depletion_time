import numpy as np
import matplotlib.pyplot as plt
import flash_amr_tools
import h5py
import scipy.constants as const
from matplotlib.colors import ListedColormap
from scipy.ndimage import uniform_filter, convolve
from matplotlib.colors import LogNorm
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
from scipy.signal import fftconvolve
import matplotlib as mpl
import matplotlib.ticker
from astropy.io import fits


mpl.rcParams['font.family'] = 'serif'
plt.rcParams.update({'font.size': 12})

filename = "..."

blist, brefs, bns = flash_amr_tools.get_true_blocks(filename)

# read in the data
pf = h5py.File(filename)
dens = pf["dens"][()][blist] 
temp = pf["temp"][()][blist]
ihp = pf["ihp "][()][blist]
iha = pf["iha "][()][blist]
icp = pf["icp "][()][blist]
ih2 = pf["ih2 "][()][blist]
ref_lvl = pf["refine level"][()][blist]
bbox = pf["bounding box"][()][blist]
bsize = pf["block size"][()][blist]
pf.close()

# in gramm
mhp = const.m_p*1e3
mha = (const.m_p + const.m_e)*1e3
mcp = (12*const.u - const.m_e)*1e3
mh2 = (2*const.m_p+2*const.m_e)*1e3

# number density - n / cm**3
n_hp = (dens * ihp) / mhp 
n_ha = (dens * iha) / mha
n_cp = (dens * icp) / mcp
n_h2 = (dens * ih2) / mh2
n_e = n_hp + n_cp

axis_len_cm = bbox[-1,:,1][0]
axis_len_pc = axis_len_cm *const.centi/const.parsec
# pixel area in pc^2
pix_ar_pc = ((axis_len_cm*2/768)*(const.centi/const.parsec))**2
pix_ar_cm = (axis_len_cm*2/768)**2

# co data from fits data 
co_data = fits.open('....fits')

cube = co_data[0].data.T    # NumPy array with data
header = co_data[0].header  # FITS header with metadata 
f0 = header["RESTFRQ"]      # restfrequency
crval3 = header["CRVAL3"]
crpix3 = header["CRPIX3"]
cdelt1 = header["CDELT1"]
cdelt2 = header["CDELT2"]
cdelt3 = header["CDELT3"]

# integrated co-intensity in K km/s
ico = np.sum(cube, axis = 2) * abs(cdelt3)*1e-3

# formula from Schruba paper - mass of h2 in M / pc^2
h2 = 4.4 * ico

# h2 map for cold gas 
def h2_map_fun(cdens_h2=h2):

    fig = plt.figure()
    ax = fig.gca()
    img = ax.imshow(
      cdens_h2.T,
      origin='lower',
      extent=[-axis_len_pc*1e-3, axis_len_pc*1e-3, -axis_len_pc*1e-3, axis_len_pc*1e-3],
      cmap='plasma',
      aspect='equal',
      norm=LogNorm()
    )
    cbar = fig.colorbar(img, ax=ax)
    cbar.set_label(r'$\Sigma_{\mathrm{H}2}~[\mathrm{M}_{\odot}~\mathrm{pc}^{-2}]$')
    tick_spacing = 0.5  
    ax.xaxis.set_major_locator(MultipleLocator(tick_spacing))
    ax.yaxis.set_major_locator(MultipleLocator(tick_spacing))
    ax.set_xlabel('X in kpc')
    ax.set_ylabel('Y in kpc')
    ax.tick_params(axis='both', which='both', direction='in', top=True, right=True)
    fig.show()

    return cdens_h2
cdens_h2=h2_map_fun(dens=dens, ih2=ih2)

# ha map SFR in M/(yr, pc^2), 
def SFR_map_fun(n_e, n_ha, n_hp):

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
    cdens = flash_amr_tools.get_cdens(em, axis=2, ref_lvl=ref_lvl, bbox=bbox, bsize=bsize, brefs=brefs, bns=bns)

    # luminosity per pixel in erg/s
    luminosity = cdens * pix_ar_cm

    # factor from Schruba paper, SFR in M/yr
    SFR_ = 5.3e-42 * luminosity 
    # now in M/(yr, pc**2)
    SFR = SFR_ / pix_ar_pc

    fig = plt.figure()
    ax = fig.gca()
    img = ax.imshow(
      SFR.T,
      origin='lower',
      extent=[-axis_len_pc/1e3, axis_len_pc/1e3, -axis_len_pc/1e3, axis_len_pc/1e3],
      cmap='viridis',
      aspect='equal',
      norm=LogNorm()
    )
    cbar = fig.colorbar(img, ax=ax)
    cbar.set_label(r'$\Sigma_{\mathrm{H}\alpha}~[\mathrm{M}_{\odot}~\mathrm{yr}^{-1}~\mathrm{pc}^{-2}]$')
    ax.tick_params(axis='both', which='both', direction='in', top=True, right=True)
    tick_spacing = 0.5  
    ax.xaxis.set_major_locator(MultipleLocator(tick_spacing))
    ax.yaxis.set_major_locator(MultipleLocator(tick_spacing))
    ax.set_xlabel('X in kpc')
    ax.set_ylabel('Y in kpc')
    fig.show()

    return SFR
SFR = SFR_map_fun(n_e, n_ha, n_hp)

def h2_peak_search_fun(dx, factorh2, pix_ar=pix_ar_pc, cdens_h2=h2):
    size = 2*dx +1
    center = size // 2  
    Y, X = np.ogrid[:size, :size] 
    dist = np.sqrt((X - center)**2 + (Y - center)**2)  
    kernel = dist <= dx 

    mask_px = kernel == True
    tot_pix_ar = mask_px.sum()*pix_ar
    
    # calculating h2 peaks
    mean_h2 = uniform_filter(cdens_h2, size=size, mode='reflect')
    mean_sq_h2 = uniform_filter(cdens_h2**2, size=size, mode='reflect')
    var_h2 = mean_sq_h2 - mean_h2**2
    var_h2 = np.clip(var_h2, 0, None)
    std_h2 = np.sqrt(var_h2)
    # condition from Schruba paper 
    mask_h2 = (cdens_h2 >= (mean_h2 + factorh2 * std_h2))
    summed_h2 = convolve(cdens_h2, kernel, mode='constant', cval=0.0)
    h2_peaks = np.zeros_like(cdens_h2)
    # divide by area to get average
    h2_peaks[mask_h2] = summed_h2[mask_h2]/tot_pix_ar
    h2_peaks[cdens_h2 < 0.3*np.max(cdens_h2)] = 0

    fig = plt.figure()
    ax = fig.gca()
    img = ax.imshow(
      cdens_h2.T,
      origin='lower',
      extent=[-axis_len_pc/1e3, axis_len_pc/1e3, -axis_len_pc/1e3, axis_len_pc/1e3],
      cmap='plasma',
      norm=LogNorm()
    )
    ax.contour(
      h2_peaks.T,
      origin='lower',
      cmap=ListedColormap(["red"]),
      aspect='equal',
      extent=[-axis_len_pc/1e3, axis_len_pc/1e3, -axis_len_pc/1e3, axis_len_pc/1e3]
    )
    cbar = fig.colorbar(img, ax=ax)
    cbar.set_label(r'$\Sigma_{\mathrm{H}2}~[\mathrm{M}_{\odot}~\mathrm{pc}^{-2}]$')
    ax.tick_params(axis='both', which='both', direction='in', top=True, right=True)
    ax.set_title(r'H2 and H2 peaks > 0.3 $\cdot~\mathrm{H2}_\mathrm{max}$', fontsize = 13)
    tick_spacing = 0.5  
    ax.xaxis.set_major_locator(MultipleLocator(tick_spacing))
    ax.yaxis.set_major_locator(MultipleLocator(tick_spacing))
    ax.set_xlim(-1,1)
    ax.set_ylim(-1,1)
    ax.set_xlabel('X in kpc')
    ax.set_ylabel('Y in kpc')
    fig.show()

    return h2_peaks
h2_peaks = h2_peak_search_fun(dx=5, factorh2=2)

def ha_peak_search_fun(dx, factorha, SFR=SFR, pix_ar=pix_ar_pc):
    size = 2*dx +1
    center = size // 2  
    Y, X = np.ogrid[:size, :size] 
    dist = np.sqrt((X - center)**2 + (Y - center)**2)  
    kernel = dist <= dx 

    mask_px = kernel == True
    tot_pix_ar = mask_px.sum()*pix_ar

    # calculating ha peaks
    mean_ha = uniform_filter(SFR, size=size, mode='reflect')
    mean_sq_ha = uniform_filter(SFR**2, size=size, mode='reflect')
    var_ha = mean_sq_ha - mean_ha**2
    var_ha = np.clip(var_ha, 0, None)
    std_ha = np.sqrt(var_ha)
    mask_ha = SFR >= (mean_ha + factorha * std_ha)
    summed_ha = convolve(SFR, kernel, mode='constant', cval=0.0)
    ha_peaks = np.zeros_like(SFR)
    # divide with area to get average 
    ha_peaks[mask_ha] = summed_ha[mask_ha]/tot_pix_ar
    # condition from Schruba paper
    ha_peaks[SFR < 0.3*np.max(SFR)] = 0

    fig = plt.figure()
    ax = fig.gca()
    img = ax.imshow(
      SFR.T*1e6,
      origin='lower',
      extent=[-axis_len_pc/1e3, axis_len_pc/1e3, -axis_len_pc/1e3, axis_len_pc/1e3],
      norm=LogNorm()
    )
    ax.contour(
      ha_peaks.T,
      origin='lower',
      cmap=ListedColormap(["blue"]),
      aspect='equal',
      extent=[-axis_len_pc/1e3, axis_len_pc/1e3, -axis_len_pc/1e3, axis_len_pc/1e3]
    )
    cbar = fig.colorbar(img, ax=ax)
    cbar.set_label(r'$\Sigma_{\mathrm{H}\alpha}~[\mathrm{M}_{\odot}~\mathrm{yr}^{-1}~\mathrm{kpc}^{-2}]$')
    ax.tick_params(axis='both', which='both', direction='in', top=True, right=True)
    ax.set_title(r'SFR and H$\alpha$ peaks > 0.3 $\cdot$ SFR$_\mathrm{max}$', fontsize = 13)
    tick_spacing = 0.5  
    ax.xaxis.set_major_locator(MultipleLocator(tick_spacing))
    ax.yaxis.set_major_locator(MultipleLocator(tick_spacing))
    ax.set_xlim(-0.9,0.9)
    ax.set_ylim(-0.9,0.9)
    ax.set_xlabel('X in kpc')
    ax.set_ylabel('Y in kpc')
    fig.show()

    return ha_peaks
ha_peaks = ha_peak_search_fun(dx=5, factorha=2)

def peak_plot(ha_peaks, h2_peaks):
    legend_elements = [
    Line2D([0], [0], color='blue', lw=2, label=r'H$\alpha$ Peak'),
    Line2D([0], [0], color='red', lw=2, label=r'H$_2$ Peak')
    ]

    fig = plt.figure()
    ax = fig.gca()
    ax.contour(
      h2_peaks.T,
      origin='lower',
      cmap=ListedColormap(["red"]),
      aspect='equal',
      extent=[-axis_len_pc/1e3, axis_len_pc/1e3, -axis_len_pc/1e3, axis_len_pc/1e3]
    )
    ax.contour(
      ha_peaks.T,
      origin='lower',
      cmap=ListedColormap(["blue"]),
      aspect='equal',
      extent=[-axis_len_pc/1e3, axis_len_pc/1e3, -axis_len_pc/1e3, axis_len_pc/1e3]
    )
    ax.legend(
    handles=legend_elements,
    loc='upper left',
    bbox_to_anchor=(1.05, 1.1),  
    borderaxespad=0.,
    frameon=False
    )
    ax.set_xlabel('X in kpc')
    ax.set_ylabel('Y in kpc')
    tick_spacing = 0.5  
    ax.xaxis.set_major_locator(MultipleLocator(tick_spacing))
    ax.yaxis.set_major_locator(MultipleLocator(tick_spacing))
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    fig.show()
plot = peak_plot(ha_peaks, h2_peaks)

def circular_aperture(dx):
    size = 2*dx + 1
    center = size // 2  
    Y, X = np.ogrid[:size, :size]  # grid of coordinates (Y, X)

    return (np.sqrt((X - center)**2 + (Y - center)**2) <= dx).astype(float) 

def t_dep_fun(dx, pix_size_pc, SFR=SFR, h2_peaks=h2_peaks, ha_peaks=ha_peaks, h2=cdens_h2):
    # pix_ar_pc = pix_size_pc**2 # in pc^2

    mask3 = ha_peaks != 0  
    mask4 = h2_peaks != 0

    aperture_ha = circular_aperture(dx)
    aperture_co = circular_aperture(dx)
      
    # calculate the surface area of the kernel in pc^2 for ha map
    mask_px = aperture_ha == 1
    tot_pix_ar = mask_px.sum()*pix_ar_pc

    summed_ha = fftconvolve(SFR, aperture_ha, mode='same')
    summed_h2 = fftconvolve(h2, aperture_co, mode='same')

    t_dep_ha = summed_h2[mask3] / summed_ha[mask3]
    t_dep_h2 = summed_h2[mask4] / summed_ha[mask4]

    mean_t_dep_ha = np.sum(t_dep_ha)/ len(t_dep_ha)
    mean_t_dep_h2 = np.sum(t_dep_h2)/ len(t_dep_h2)

    return mean_t_dep_ha, mean_t_dep_h2, tot_pix_ar

dx_array = np.arange(5,405,5)
mean_t_dep_arr = np.array([t_dep_fun(dx, pix_size_pc=pix_ar_pc) for dx in dx_array])
t_dep_ha, t_dep_h2, apertures = mean_t_dep_arr.T

diameter = 2*np.sqrt(apertures/const.pi)

tdep_total = np.sum(cdens_h2)/np.sum(SFR)
h2_total = np.sum(cdens_h2)

textstr = '\n'.join((
    r'$\tau_\mathrm{dep, tot}$ = %.2f [Gyr]' % (tdep_total*1e-9, ),
    r'total $\Sigma_\mathrm{H2}$ = %.2f [M$_{\odot}$ pc$^{-2}]$' % (h2_total, )))
props = dict(boxstyle='round', facecolor='white', edgecolor='grey', alpha=0.5)
fig = plt.figure(figsize=(8,8))
ax = fig.gca()
ax.scatter(diameter, np.log10(t_dep_h2), s=5, label='Apertures centered on CO', color='r')
ax.scatter(diameter, np.log10(t_dep_ha), s=5, label=r'Apertures centered on H$\alpha$', color='b')
ax.set_title(r'Depletion Time based on H2')
ax.set_xlabel(r'Aperture Diameter [pc]')
ax.set_ylabel(r'Depletion Time $log_{10}(\tau_\mathrm{dep})$ [yr]')
ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator())
ax.text(0.57, 0.11, textstr, transform=ax.transAxes, fontsize=12,
        verticalalignment='top', bbox=props,  family='serif')
ax.tick_params(axis='both', which='both', direction='in', top=True, right=True)
ax.legend()
fig.show()