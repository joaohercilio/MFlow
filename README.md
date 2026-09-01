# MFlow

A moment-representation lattice Boltzmann solver for AMD and NVIDIA GPUs.

## AMD

```bash
sudo wget -qO /etc/apt/keyrings/rocm.asc https://repo.radeon.com/rocm/rocm.gpg.key
echo 'deb [signed-by=/etc/apt/keyrings/rocm.asc] https://repo.radeon.com/rocm/apt/7.1.1 noble main' | sudo tee /etc/apt/sources.list.d/rocm.list
printf 'Package: *\nPin: origin repo.radeon.com\nPin-Priority: 1001\n' | sudo tee /etc/apt/preferences.d/rocm
sudo apt update && sudo apt install -y build-essential cmake rocm-hip-sdk
sudo usermod -aG render,video $USER
```

Log out and back in, then check that the GPU is visible:

```bash
rocminfo | grep gfx
```

## NVIDIA

```bash
sudo apt install -y build-essential cmake nvidia-cuda-toolkit hip-runtime-nvidia
```

## Building

```bash
cmake -S . -B build
cmake --build build -j
```

## Running a case

```bash
bin/mflow -dict cases/TaylorGreen/2500_128/case.dict
```

or from inside the case folder:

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
