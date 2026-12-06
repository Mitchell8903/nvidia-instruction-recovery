// task: Update ocean mixed layer temperature using surface fluxes (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   old_temp: [in] - Old ocean temperatures at grid points
//        surface_flux: [in] - Surface heat fluxes for each grid point
//        new_temp: [out] - Updated ocean temperatures at grid points
// bounds: 0 <= i < width * height
// launch: gridDim.x * blockDim.x == width * height

__device__ float update_temperature(float old_temp, float surface_flux) {
    return old_temp + surface_flux;
}

extern "C" __global__ void kernel_entry(float* old_temp, float* surface_flux, float* new_temp, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= width * height) {  // Out-of-bounds write here
        new_temp[idx] = update_temperature(old_temp[idx], surface_flux[idx]);
    }
}
