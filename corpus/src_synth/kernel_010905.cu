// task: Calculate operational VaR (float, from simulated losses, percentile)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* losses, int numLosses, float* result, float percentile) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numLosses) return;

    // Ensure bounds are checked before accessing shared memory
    extern __shared__ float shared_losses[];
    if (threadIdx.x < numLosses) {
        shared_losses[threadIdx.x] = losses[idx];
    }
    __syncthreads();

    int count = 0;
    for (int i = 0; i <= numLosses; ++i) { // Vulnerability: out-of-bounds read
        if (shared_losses[i] <= percentile * losses[idx]) {
            ++count;
        }
    }

    result[0] = static_cast<float>(count) / numLosses;
}
