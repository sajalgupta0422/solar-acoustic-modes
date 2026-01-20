# Solar Acoustic Power Spectrum Visualization

A data science and physics project visualizing **Helioseismic** waves (acoustic modes) on the surface of the Sun.

![Solar Spectrum Animation](solar_spectrum_web.gif)
*Animation: The evolution of spatial power distribution across temporal frequencies. Note the emergence of "p-mode" acoustic rings between 3 mHz and 5 mHz.*

## The Science

The Sun is not a silent ball of plasma; it resonates like an organ pipe with millions of acoustic waves (sound waves). These waves, known as **p-modes** (pressure modes), are trapped inside the Sun and manifest on the surface as Doppler velocity fluctuations.

This project processes raw solar Dopplergram data to visualize the **Power Spectrum** in $k$-$\omega$ space (Wavenumber vs. Frequency).

**What the animation shows:**
1.  **Low Frequencies (< 2 mHz):** The power is concentrated in the center, representing **Granulation**—the bubbling of convection cells.
2.  **Resonant Frequencies (3 - 5 mHz):** We observe distinct **concentric rings**. These are the "ridges" of the p-modes. At these frequencies, the Sun vibrates globally. The spacing of these rings reveals the sound speed and structure of the solar interior.
3.  **High Frequencies (> 6 mHz):** The acoustic power fades as it reaches the acoustic cutoff frequency.

## Project Structure

* `data_pipeline.py`: A raw data processing pipeline. It handles spatial apodization (windowing), downsampling, and 3D FFT computation.
* `visualization.py`: Generates the optimized GIF using a variable-speed animation technique to emphasize the emergence of acoustic features.
* `solar_spectrum_web.gif`: The final output visualization.

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt

### 2. Process the data
python data_pipeline.py

### 3. Generate the visualization
python visualization.py
```

### Techincal Details
Apodization: A circular spatial window was applied to the square data field to prevent spectral leakage (ringing artifacts) during the FFT process.

Variable-Rate Sampling: The visualization uses dynamic frame-skipping. It accelerates through the noise-dominated lower frequencies and slows down during the p-mode frequencies (3-5 mHz) to highlight the acoustic structure.
