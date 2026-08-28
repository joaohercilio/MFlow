# MFlow

A moment-representation lattice Boltzmann solver for AMD/NVIDIA GPUs.

### NVIDIA

```bash
sudo apt install build-essential cmake nvidia-cuda-toolkit hip-runtime-nvidia
```

### AMD

```bash
sudo apt install build-essential cmake hipcc
```

## Building

```bash
cmake -S . -B bin
cmake --build bin -j
```

## Running a case

```bash
bin/mflow -dict cases/TaylorGreen/2500_128/case.dict
```
or run directly inside the case folder with 
```bash
bash run.sh
```

## Double precision

Edit `include/core/Precision.hpp`:

```cpp
using dfloat = double;
#define SIN sin
#define COS cos
```
