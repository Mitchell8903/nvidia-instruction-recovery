// task: CEM calculate bandwidth of a resonator (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* input - pointer to input array
// bounds: input is non-null and has at least gridDim.x * blockDim.x elements
// launch: N/A

__device__ float compute_bandwidth(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(float* input) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float bandwidth = compute_bandwidth(input[idx], input[idx + 1]);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(&input[idx / blockDim.x], bandwidth);
    }
}
