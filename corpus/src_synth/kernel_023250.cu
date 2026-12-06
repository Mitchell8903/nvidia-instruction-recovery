// task: Romberg Integration (first Richardson step) for float exponential function (exp(x)) with per-block partial sums to global memory with vector loads
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    __shared__ float sdata[256];

    // Thread ID within the block and grid
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Global index
    long long gidx = (long long)bid * blockDim.x + tid;

    // Load data from global memory to shared memory
    if (gidx < size) {
        sdata[tid] = input[gidx];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Grid-stride loop for partial sums in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) { // Injected divergence
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write the block's partial sum to global memory
    if (tid == 0) {
        output[bid] = sdata[0];
    }
}
