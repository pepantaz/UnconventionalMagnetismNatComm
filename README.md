# Unconventional magnetism mediated by spin-phonon-photon coupling

This project produces the figures appearing on the above-mentioned article. More specifically one can find

- Multi-layer Green functions
- Magnetoelastic coupling
- Phase transition analysis
- Figure reproduction (Fig1b, Fig2, Fig3b)

There are two implementations: the C++ code (this section) and a [Python port](#python-version) in `python/`.

## Dependencies (C++)

- CMake >= 3.16 and a C++17 compiler
- [Eigen 3](https://eigen.tuxfamily.org)
- [OpenCV](https://opencv.org)
- [Boost](https://www.boost.org) (header-only; Bessel functions from `boost/math`)
- Python 3 with `numpy` and `matplotlib` (required: `matplotlib-cpp` draws Fig. 2 and Fig. 3b)

On macOS with Homebrew:

```bash
brew install cmake eigen opencv boost
```

If CMake picks the wrong Python (e.g. one without NumPy/matplotlib), pass it explicitly with
`-DPython3_EXECUTABLE=/path/to/python3`.

## Build

```bash
cmake -S . -B build
cmake --build build
```

## Run

Run from the directory where you want the images to be written:

```bash
./build/unconventional_figures
```

This writes `Fig1b.png`, `Fig2.png` and `Fig3b.png` to the current directory
(plus a temporary `.__tmp_panel.png` used while assembling Fig. 2).

## Python version

A Python port lives in `python/` (requires `numpy`, `scipy`, `matplotlib`; no OpenCV/Boost/Eigen):

```bash
cd python
pip install -r requirements.txt
python -m unconventional_magnetism --outdir out        # Fig1b.png, Fig2.png, Fig3b.png
python -m unconventional_magnetism fig2 --outdir out   # a single figure
python -m pytest tests                                 # checks against C++ reference values
```

Fig. 3 takes about 90 s. The retarded `MultiLayerGF` (not used by any figure) is not ported.
