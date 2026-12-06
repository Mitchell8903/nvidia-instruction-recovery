// task: Calculate `float` ocean surface freshwater flux.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* h_flux - output array for freshwater flux
//         const float* h_u - input array for u-component of wind velocity
//         const float* h_v - input array for v-component of wind velocity
//         const float* h_s - input array for sea surface temperature
//         int width, height - dimensions of the arrays
// launch: grid-stride loop, 1D block with shared memory

__device__ float compute_flux(float u, float v, float s) {
    // Example flux computation (simplified)
    return 0.5f * u * v * s;
}

extern "C" __global__ void kernel_entry(float* h_flux, const float* h_u, const float* h_v, const float* h_s, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    extern __shared__ float s_u[];
    extern __shared__ float s_v[];
    extern __shared__ float s_s[];

    long long idx = y * width + x;
    s_u[threadIdx.x] = h_u[idx];  // OOB read: should be h_u[idx + 1]
    s_v[threadIdx.x] = h_v[idx];
    s_s[threadIdx.x] = h_s[idx];

    __syncthreads();

    if (threadIdx.x == 0) {
        h_flux[idx] = compute_flux(s_u[0], s_v[0], s_s[0]);
    }
}
