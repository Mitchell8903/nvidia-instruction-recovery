// task: Cooperative groups block-level reduction sum
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float reduce_block(float input) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    shared[tid] = input;
    // Removed __syncthreads()

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            shared[tid] += shared[tid + s];
        // Missing __syncthreads()
    }

    return shared[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = tid + bid * blockDim.x;

    if (idx >= n)
        return;

    float sum = reduce_block(input[idx]);
    if (tid == 0) {
        atomicAdd(output + bid, sum);
    }
}
