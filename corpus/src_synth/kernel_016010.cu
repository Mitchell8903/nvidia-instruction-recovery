// task: Apply radiative forcing boundary condition to a 3D temperature field (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *temperature : Pointer to the 3D temperature field.
// bounds: Temperature field is a 3D array with dimensions [nx, ny, nz].
// launch: Grid size (nx, ny, 1), Block size (1, 1, 1).

__device__ void apply_radiative_forcing(float *temperature, int nx, int ny, int nz, float forcing) {
    long long idx = blockIdx.x + threadIdx.x;
    if (idx < nx * ny * nz) {
        long long x = idx % nx;
        long long y = (idx / nx) % ny;
        long long z = idx / (nx * ny);
        temperature[idx] += forcing;
    }
}

extern "C" __global__ void kernel_entry(float *temperature, int nx, int ny, int nz, float forcing) {
    apply_radiative_forcing(temperature, nx, ny, nz, forcing);
}
