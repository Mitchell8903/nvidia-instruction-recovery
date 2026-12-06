// task: Sample particle energies from a power law distribution (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float u = __fdividef(idx, n);
    float energy = powf(u, -1.0f / 2.0f); // Power law distribution with exponent -1/2
    out[idx] = energy;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
