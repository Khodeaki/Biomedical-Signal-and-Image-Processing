# Biomedical Signal and Image Processing

**Amirali Akbari** · Engineering Mathematics · Sharif University of Technology

[Read the 51-page report](docs/Engineering-Mathematics-Report.pdf) · [Run the experiments](#run-the-experiments) · [View the measurements](results/filters.txt)

How much of an MRI can you recognize from its high frequencies alone? The middle image retains a square around the center of the Fourier spectrum. The right image keeps the complementary frequencies. The broad intensity patterns disappear, but the tissue boundaries are still visible.

![Brain MRI with low-pass and high-pass reconstructions](docs/latex/424.png)

This project starts with noise in a one-dimensional sinusoid and follows the same ideas into MRI filtering and radiograph enhancement. The figures come from the original report. The numerical results below come from rerunning the Python scripts.

## Which part of the spectrum carries shape?

[The phase-swap experiment](src/P4_frequency_domain/425.py) takes two 442 × 442 images and reconstructs each with the other image's phase. For spectra A and B, the first reconstruction uses the magnitude of A and phase of B. The second reverses those roles.

![Two Fourier reconstructions with swapped phase](docs/latex/4252.png)

The outlines follow the phase donor more closely than the magnitude donor. The magnitude still affects contrast and texture. These spectra are computed from image files, not acquired scanner k-space.

## Removing impulse noise

[The spatial filtering experiment](src/P5_Filters/55.py) compares three 3 × 3 filters against a reference image. For the brain image, 5% of pixels are assigned black and 5% white in expectation. The spine experiment uses the supplied noisy and reference pair.

| Method | Brain SNR (dB) | Brain PSNR (dB) | Spine SNR (dB) | Spine PSNR (dB) |
|---|---:|---:|---:|---:|
| Noisy input | 3.86 | 14.18 | −1.67 | 9.73 |
| Mean | 11.83 | 22.15 | 5.13 | 16.53 |
| Gaussian | 11.59 | 21.91 | 4.90 | 16.30 |
| Median | **22.83** | **33.15** | **14.31** | **25.71** |

The median improved spine PSNR by **15.98 dB** over the noisy input. A single extreme pixel shifts the local mean but often leaves the median close to its original value. The ranking is specific to these images and this noise pattern.

## Preserving detail

| Radiograph sharpening | MRI diffusion |
|---|---|
| ![Original and sharpened hand radiograph](docs/latex/612.png) | ![Brain MRI before diffusion and after 15 and 30 iterations](docs/latex/7231.png) |
| [Unsharp masking](src/P6_Image_Enhancement/62.py) adds 1.2 times the detail residual to the original. | [Anisotropic diffusion](src/P7_Anisotropic_Diffusion/74.py) reduces smoothing across strong gradients. |

The [diffusion comparison](results/diffusion.txt) measures changes relative to the input itself. A higher PSNR here means less change. It cannot establish better denoising or diagnostic accuracy. The four-neighbor implementation uses periodic boundaries through NumPy roll.

## Run the experiments

Tested with Python 3.12. From the repository root in Windows PowerShell:

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/P4_frequency_domain/425.py
.\.venv\Scripts\python.exe src/P5_Filters/55.py
.\.venv\Scripts\python.exe verify.py
~~~

On macOS or Linux, create the environment with python3.12 -m venv .venv and use .venv/bin/python for the remaining commands. Close each plot window to advance. The verification command runs without opening windows. It checks that all 22 scripts exit successfully and compares 32 SNR and PSNR values to the saved baselines within 0.05 dB. Some scripts only define functions. This check does not evaluate every function or inspect plot quality.

| Report section | Code | Entry point |
|---|---|---|
| 3 · Noise statistics and SNR | [Noise models](src/P3_Noise/) | [326.py](src/P3_Noise/326.py) |
| 4 · Fourier analysis | [Frequency filters](src/P4_frequency_domain/) | [4242.py](src/P4_frequency_domain/4242.py) |
| 5 · Spatial filters | [Manual kernels](src/P5_Filters/) | [55.py](src/P5_Filters/55.py) |
| 6 · Image enhancement | [Detail and edge boosting](src/P6_Image_Enhancement/) | [62.py](src/P6_Image_Enhancement/62.py) |
| 7 · Anisotropic diffusion | [Iterative smoothing](src/P7_Anisotropic_Diffusion/) | [75.py](src/P7_Anisotropic_Diffusion/75.py) |

## Reproduction notes

- The [PDF](docs/Engineering-Mathematics-Report.pdf) and [LaTeX source](docs/latex/main.tex) preserve the submitted report. Use the scripts in src for portable paths. The original filenames retain the section numbers.
- Random experiments use seed 42. The noise sweep uses a² as NumPy's normal standard deviation, so the variance is a⁴. Section 3 plots linear SNR. The image tables use decibels.
- MRI_2.png is the second Fourier input. The spine comparison uses spine_MRI_image.jpg. These files are distinct.
- The images are course materials for educational analysis. Their redistribution rights have not been independently established. This repository makes no clinical claims.
