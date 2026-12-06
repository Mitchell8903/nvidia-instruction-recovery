// task: Compute `float` ocean turbulent heat flux at surface.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   otf[] - output turbulent heat flux (float), 
//         u[] - wind speed in x direction (float),
//         v[] - wind speed in y direction (float),
//         t[] - temperature (float),
//         h[] - height (float),
//         dx, dy - grid spacing (float)
// bounds: 1D array of size n for each input except dx and dy
// launch: 1D grid with block size at least 32

__device__ float compute_turbulent_heat_flux(float u, float v, float t, float h) {
    // Example formula for turbulent heat flux
    return u * v * (t - h);
}

extern "C" __global__ void kernel_entry(float* otf, const float* u, const float* v, const float* t, const float* h, int n, float dx, float dy) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Removed the bounds guard
        float ux = __ldg(&u[idx]);
        float uy = __ldg(&v[idx]);
        float tz = __ldg(&t[idx]);
        float hh = __ldg(&h[idx]);

        otf[idx + 1] = compute_turbulent_heat_flux(ux, uy, tz, hh);  // Shifted the write index by +1
    }
}
