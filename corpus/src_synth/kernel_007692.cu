// task: Compute viscosity force using a warp-level reduction for sum contributions (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ forces, const float* __restrict__ densities, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float force = 0.0f;
    // Warp-level reduction for viscosity force
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        __syncthreads();
        if (threadIdx.x < offset) {
            forces[idx] += forces[idx + offset];  // WAW race here
        }
    }

    // Write the result back to global memory
    if (threadIdx.x == 0) {
        forces[idx] = force;
    }
}
