// task: Perform 1D in-place float2 IFFT (split-radix)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to the input data, n: size of the array
// bounds: n must be a power of two
// launch: gridDim.x = 1, blockDim.x = n/2, shared memory not used

extern "C" __global__ void kernel_entry(float* input, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    float t0 = input[idx];
    float t1 = input[n - 1 - idx];

    if (threadIdx.x < n/4) { __syncthreads(); } // Injected barrier divergence

    input[idx] = t0 + t1;
    input[n - 1 - idx] = t0 - t1;
}
