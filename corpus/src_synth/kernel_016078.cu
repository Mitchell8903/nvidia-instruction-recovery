// task: Update ocean mixed layer depth based on buoyancy flux (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* buooyancy_flux, float* depth, int* valid, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    if (valid[idx] == 1) {
        if (threadIdx.x < 32) { __syncthreads(); }
        depth[idx] += buooyancy_flux[idx];
    }
}
