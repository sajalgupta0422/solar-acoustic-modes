import numpy as np
from astropy.io import fits
from skimage.measure import block_reduce
import os
import sys

# --- CONFIGURATION ---
# We use a generic name for the portfolio. 
# Users must rename their downloaded file to this.
INPUT_FILENAME = 'solar_data.fits' 
OUTPUT_FILENAME = 'fft_mean_window_shift.npz'
DATA_URL = "http://hmi.stanford.edu/rings/products/hmi.rdVtrack_fd15.html"

def process_solar_data():
    """
    Reads solar observation data (Dopplergrams), applies spatial apodization, 
    downsamples for memory efficiency, and computes the 3D Power Spectrum.
    """
    
    # 1. Check if data exists
    if not os.path.exists(INPUT_FILENAME):
        print(f"\n[ERROR] File '{INPUT_FILENAME}' not found.")
        print("-" * 60)
        print(f"To run this pipeline, you need raw solar Dopplergram data.")
        print(f"1. Visit the HMI Data Products page: {DATA_URL}")
        print(f"2. Download a tracked region FITS file (ending in .V.fits).")
        print(f"3. Rename the downloaded file to '{INPUT_FILENAME}' and place it in this folder.")
        print("-" * 60)
        return

    print(f"--- Loading data from {INPUT_FILENAME} ---")
    try:
        with fits.open(INPUT_FILENAME) as hdulist:
            # Load data and ensure float precision
            data = hdulist[0].data.astype('float64') 
    except Exception as e:
        print(f"Error opening FITS file: {e}")
        return
    
    nt, nx, ny = data.shape
    print(f"Original Data Shape: {data.shape} (Time, X, Y)")

    # 2. Spatial Windowing (Apodization)
    # We apply a circular window to smooth the edges to zero. 
    # This prevents spectral leakage (ringing artifacts) in the FFT.
    print("--- Applying Spatial Window (Apodization) ---")
    R = nx / 2
    y, x = np.ogrid[:nx, :ny]
    dist_sq = (x - R)**2 + (y - R)**2
    window = 1 - (dist_sq / R**2)
    window[dist_sq >= R**2] = 0  # Mask values outside the radius
    
    # Apply window to all time steps
    data_windowed = data * window[np.newaxis, :, :]
    
    # Free up memory
    del data, window

    # 3. Downsampling
    # We average 2x2 spatial blocks to reduce file size and processing time.
    # Time dimension is preserved.
    print("--- Downsampling Data (2x2 spatial binning) ---")
    data_reduced = block_reduce(data_windowed, block_size=(1, 2, 2), func=np.mean)
    print(f"Reduced Data Shape: {data_reduced.shape}")
    del data_windowed

    # 4. 3D FFT
    print("--- Computing 3D Fast Fourier Transform ---")
    fft_data = np.fft.fftn(data_reduced)
    del data_reduced

    # 5. FFT Shift
    # Shifts the zero-frequency component to the center of the spectrum
    print("--- Shifting Spectrum Center ---")
    fft_shifted = np.fft.fftshift(fft_data)
    del fft_data

    # 6. Save
    print(f"--- Saving processed data to {OUTPUT_FILENAME} ---")
    np.savez(OUTPUT_FILENAME, fft_sh=fft_shifted)
    print("Done! You can now run 'visualization.py'.")

if __name__ == "__main__":
    process_solar_data()