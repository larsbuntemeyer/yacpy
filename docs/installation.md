# Installation

`yacpy` needs the YAC library and its Python bindings (Many big thanks to [Joseph H Kennedy]https://github.com/jhkennedy for making yac (and yaxt) available through conda!). They are installed from conda-forge together with YAxt and MPI, so create a conda environment first:

```bash
conda create -n yac -c conda-forge yac yaxt numpy scipy xarray
conda activate yac
```

Then install `yacpy` from a clone of the repository. `--no-deps` keeps pip from replacing the conda packages:

```bash
git clone https://github.com/larsbuntemeyer/yacpy.git
cd yacpy
pip install -e . --no-deps
```

Check that it works:

```python
import yac
import yacpy
```

## For the examples

The example notebooks use a few more packages:

```bash
conda install -n yac -c conda-forge xesmf matplotlib cartopy pandas pooch netcdf4 cftime
```

`xesmf` is only needed for the comparison notebook, and `pooch`, `netcdf4` and `cftime` only for the `rasm` demo data.

## Building the documentation

```bash
pip install -e ".[docs]"
mkdocs serve
```

The API reference is read from the docstrings without importing the package, so building the docs does not need YAC. The notebooks are shown with the outputs stored in them; they are not executed during the build.
