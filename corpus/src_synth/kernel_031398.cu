// task: Update temperature field with phase change latent heat (double, energy balance update)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   T: double pointer to temperature field, L: double latent heat of phase change
// bounds: T is a 2D grid, L is a scalar value
// launch: grid-stride loop over the 2D temperature field

extern "C" __global__ void kernel_entry(double* T, const double L) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= gridDim.x * blockDim.x || y >= gridDim.y * blockDim.y) return;

    // Compute global index
    long long idx = y * gridDim.x * blockDim.x + x;

    // Shared memory for current temperature value
    __shared__ double s_T;
    s_T = T[idx]; // Out-of-bounds read here, as we are reading beyond the last element
    __syncthreads();

    // Update temperature with latent heat (simplified example)
    s_T += L;

    // Write back updated temperature
    T[idx] = s_T;
}
