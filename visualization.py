import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec

# --- 1. WEB-OPTIMIZED AESTHETICS ---
plt.style.use('dark_background')
plt.rcParams.update({
    'font.size': 12,           
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'font.family': 'sans-serif',
    'grid.alpha': 0.3,
    'grid.linestyle': ':'
})

# --- 2. LOAD & PROCESS DATA ---
try:
    data_values = np.load('fft_mean_window_shift.npz')
except FileNotFoundError:
    print("Error: Data file not found. Please run 'data_pipeline.py' first.")
    exit()

r_sun = 6.95508e+8
C1 = 1e-6*((0.04*(2*np.pi*r_sun))/360.)
fft_sh = data_values['fft_sh'] * 1e-6
del data_values

nt = len(fft_sh[:,0,0])
freqrows = np.sort(np.fft.fftfreq(fft_sh[0,:,:].shape[0], d=C1))
freq_t = np.sort(np.fft.fftfreq(fft_sh[:,0,0].shape[0], d=45))
start_idx = int(nt/2)

print("Pre-calculating frames...")

# 1D Power (Background)
tot_pow = np.sum(np.abs(fft_sh)**2, axis=(1,2))
log_tot_pow = np.log(tot_pow)

# 2D Images
# We calculate everything, but we will only PLOT up to 0.007 Hz later
relevant_data = fft_sh[start_idx:, :, :]
precomputed_images = np.log(np.abs(relevant_data)**2 + 1e-10)

# --- 3. SIZE REDUCTION LOGIC ---

# A. Frequency Cutoff (Stop at 0.007 Hz)
freq_slice = freq_t[start_idx:]
cutoff_freq = 0.007
max_frame_idx = np.searchsorted(freq_slice, cutoff_freq)

# B. Smart Frame Selection (Variable Speed)
# Slow motion zone: 0.002 Hz to 0.005 Hz
idx_slow_start = np.searchsorted(freq_slice, 0.002)
idx_slow_end = np.searchsorted(freq_slice, 0.005)

# 1. Start to Slow Zone: FAST (Step 12)
part1 = list(range(0, idx_slow_start, 12))
# 2. The "Action" Zone: SLOW (Step 2)
part2 = list(range(idx_slow_start, idx_slow_end, 2))
# 3. End Zone: FAST (Step 12)
part3 = list(range(idx_slow_end, max_frame_idx, 12))

indices_to_plot = part1 + part2 + part3
print(f"Generating GIF with {len(indices_to_plot)} optimized frames...")

# C. Calculate Color Limits
subset_max = np.max(precomputed_images[:max_frame_idx])
v_max_limit = subset_max * 0.25

# --- 4. COMPACT PLOT SETUP ---
fig = plt.figure(figsize=(10, 5)) 
gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1.1], wspace=0.25)

# Left Plot (1D Controller)
ax1 = fig.add_subplot(gs[0])
ax1.plot(freq_slice[:max_frame_idx], log_tot_pow[start_idx:start_idx+max_frame_idx], 
         color='white', linewidth=2.0, alpha=0.9)
ax1.set_xlim(0, cutoff_freq)
ax1.set_xlabel('Frequency [Hz]')
ax1.set_ylabel('Log Total Power')
ax1.grid(True)

# Dashed Cyan Tracker
tracker_line = ax1.axvline(x=freq_slice[0], color='cyan', linestyle='--', linewidth=2)
freq_text = ax1.text(0.05, 0.9, '', transform=ax1.transAxes, color='cyan', fontweight='bold')

# Right Plot (2D Screen)
ax2 = fig.add_subplot(gs[1])
im = ax2.imshow(precomputed_images[0], origin='lower', cmap='inferno', 
                extent=[freqrows.min(), freqrows.max(), freqrows.min(), freqrows.max()], 
                aspect='equal', vmin=0, vmax=v_max_limit)

ax2.set_xlabel(r'$k_x$ [Mm$^{-1}$]')
ax2.set_ylabel(r'$k_y$ [Mm$^{-1}$]')
ax2.set_title('Spatial Power Spectrum', pad=10, fontsize=12, color='#dddddd')

cbar = fig.colorbar(im, ax=ax2, label='Log Power', fraction=0.046, pad=0.04)
cbar.solids.set_edgecolor("face")

# --- 5. ANIMATION & SAVING ---
def update(frame_idx):
    current_freq = freq_slice[frame_idx]
    tracker_line.set_xdata([current_freq])
    freq_text.set_text(f'{current_freq:.4f} Hz')
    im.set_data(precomputed_images[frame_idx])
    return tracker_line, freq_text, im

ani = animation.FuncAnimation(fig, update, frames=indices_to_plot, interval=50, blit=False)

print("Saving optimized GIF...")
# DPI=72 is optimal for web
ani.save('solar_spectrum_web.gif', writer='pillow', fps=20, dpi=72)
print("Done! Check 'solar_spectrum_web.gif'.")
plt.close()