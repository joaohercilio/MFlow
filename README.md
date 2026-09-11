# MFlow

A moment-representation lattice Boltzmann solver for AMD and NVIDIA GPUs.

## What the build needs

The solver is written against the HIP API and compiled by the vendor's own
compiler: `hipcc` on AMD, `nvcc` on NVIDIA. On NVIDIA the HIP headers are a
thin layer that turns every `hip*` call into the `cuda*` one, so the only
things needed are the CUDA toolkit and those headers.

| | AMD | NVIDIA |
|---|---|---|
| driver | ROCm | NVIDIA driver, new enough for the toolkit |
| compiler | `rocm-hip-sdk` (clang + HIP runtime + hipFFT) | CUDA toolkit >= 12.8, with cuFFT |
| HIP headers | part of the SDK | `hip-runtime-nvidia`, from the ROCm repository |
| build | CMake >= 3.24, a C++20 compiler | same |

The GPU code is compiled for the GPU of the build machine (`-arch=native`), so
the toolkit has to know the card: an RTX 50 series needs CUDA >= 12.8.

The reference NVIDIA machine is Arch Linux with `cuda 13.3`, `hip-runtime-nvidia 7.2`,
`gcc 16` and `cmake 4.4`, all from the distribution's repositories:

```bash
sudo pacman -S base-devel cmake cuda hip-runtime-nvidia
```

### NVIDIA on Debian or Ubuntu

The toolkit in Debian's own repositories is too old for current cards, and the
HIP headers are not packaged there at all, so both come from the vendors.
Shown for Ubuntu 24.04 (`noble`); pick the matching distribution in the URLs.

```bash
# CUDA toolkit and driver, from NVIDIA
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update && sudo apt install -y cuda

# HIP headers for NVIDIA, from the ROCm repository (depends on the cuda package above)
sudo wget -qO /etc/apt/keyrings/rocm.asc https://repo.radeon.com/rocm/rocm.gpg.key
echo 'deb [signed-by=/etc/apt/keyrings/rocm.asc] https://repo.radeon.com/rocm/apt/7.1.1 noble main' | sudo tee /etc/apt/sources.list.d/rocm.list
printf 'Package: *\nPin: origin repo.radeon.com\nPin-Priority: 1001\n' | sudo tee /etc/apt/preferences.d/rocm
sudo apt update && sudo apt install -y build-essential cmake hip-runtime-nvidia
```

Reboot for the driver, then check both halves:

```bash
nvidia-smi                      # the card and the driver
/usr/local/cuda/bin/nvcc --version
ls /opt/rocm/include/hip/hip_runtime.h
```

`nvcc` lives in `/usr/local/cuda/bin`; either put it on `PATH` or pass it to
CMake with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`. The HIP headers
under `/opt/rocm/include` are picked up by the CMake file when that directory
exists.

### AMD on Debian or Ubuntu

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

## Building

```bash
cmake -S . -B build
cmake --build build -j
```

The CMake file picks HIP when `/dev/kfd` (an AMD GPU) exists and CUDA
otherwise; the binary lands in `bin/mflow`.

## Running a case

```bash
bin/mflow -dict cases/Poiseuille/64/case.dict
```

Each case folder has a `run.sh` that generates its inputs, runs and post-processes.
`-restart` resumes from the `checkpoint.bin` next to the dictionary.

## The case dictionary

Every block is optional except `geometry`, `collision`, `timeControl` and
`boundaries`. Lengths are lattice units, so a domain of `nx` nodes is `nx - 1`
long. Paths are relative to the dictionary.

```
geometry        { nx 64;  ny 64;  nz 64; }   // multiples of the block size, 8

collision       { tau  0.8; }                 // relaxation time, > 0.5

force                                          // body force, one of
{
    value           1e-6 0 0;                 //   uniform
    file            force.raw;                //   3 float32 per node, z-major
}

initialField    { file  init.raw; }           // 4 float32 per node (rho ux uy uz),
                                              // or 10 with the strain rate; rest if absent
timeControl     { nSteps  10000; }

boundaries                                     // periodic, wall, movingWall u v w
{
    xMin periodic;  xMax periodic;
    yMin wall;      yMax movingWall 0.05 0 0;
    zMin periodic;  zMax periodic;
}
```

Outputs share one schedule: `writeInterval` steps, from `startStep` (default 0)
on, plus the last step of the run. Each writes to the folder of its own name.

```
vti                                            // vti/step_XXXXXX.vti
{
    writeInterval   1000;
    startStep       5000;
    fields          (rho u nodeKind strainRate);   // default rho u
}

globalQuantities                               // globalQuantities/<name>.dat
{
    conservation    { writeInterval  100; }   // mass and momentum
    turbulence      { writeInterval  100; }   // kinetic energy, dissipation, Reynolds stresses
    spectrum        { writeInterval  100; }   // energy spectrum E(k), one row per step
}

probes                                         // probes/<name>.dat: step rho ux uy uz
{
    writeInterval   10;
    centre          32 32 32;                 // node coordinates
}

checkpoint      { writeInterval  50000; }     // checkpoint.bin
```

`turbulence` and `strainRate` read the strain rate off the non-equilibrium
moments and need `tau != 1`.

## Double precision

Edit `include/core/Precision.hpp`:

```cpp
using dfloat = double;
```
