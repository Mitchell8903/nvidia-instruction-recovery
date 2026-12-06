// task: Evaluate shortwave `float` net radiation flux at surface.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* out - output buffer for flux values
// bounds: *out is valid for [0, grid_size)
// launch: any positive grid/block size

__device__ void compute_flux(float& flux) {
    // Placeholder for the actual flux computation logic
    flux = 1.0f; // Example value
}

extern "C" __global__ void kernel_entry(float* out, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= grid_size) { // Introduce oob_read vulnerability
        float flux;
        compute_flux(flux);
        out[idx] = flux; // Out-of-bounds write
    }
}
