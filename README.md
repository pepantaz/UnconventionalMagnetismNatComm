# Unconventional magnetism mediated by spin-phonon-photon coupling

This project produces the figures appearing on the above-mentioned article. More specifically one can find

- Multi-layer Green functions
- Magnetoelastic coupling
- Phase transition analysis
- Figure reproduction (Fig2, Fig3)

## Dependencies

- CMake
- Eigen
- OpenCV
- Python (for matplotlib-cpp, optional)

## Run
./unconventional_figures

## Build
```bash
mkdir build
cd build
cmake ..
cmake --build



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
