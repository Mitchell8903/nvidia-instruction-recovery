// task: Generate a prefix sum of active rays for compaction (int, inclusive scan, warp-level)
// injection_type: waw_data_race

// args:   output: prefix sum result; input: active rays; N: number of rays
// bounds: 0 <= N <= 1024, no negative indices in input or output
// launch: N = blockDim.x * gridDim.x

#include <cuda_runtime.h>

__device__ int warpReduce(int a) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        a += __shfl_down_sync(0xFFFFFFFF, a, offset);
    return a;
}

extern "C" __global__ void kernel_entry(int* output, const int* input, int N) {
    __shared__ int shared[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < N) {
        shared[tid] = input[i];
    } else {
        shared[tid] = 0;
    }
    __syncthreads();

    // Inclusive scan within the warp
    for (int s = 1; s < 32; s *= 2) {
        int val = __shfl_down_sync(0xFFFFFFFF, shared[tid], s);
        if (tid >= s)
            shared[tid] += val;
    }

    // Store result in output array
    if (i < N) {
        output[i] = shared[tid];  // WAW race here: multiple threads write to the same memory address without coordination.
    }
}
