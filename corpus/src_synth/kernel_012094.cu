// task: Cardinality of a sorted `int` array, using a global counter shared across blocks.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int N, int* output) {
    extern __shared__ int shared_counter[];

    // Initialize shared memory
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= N) {
        shared_counter[threadIdx.x] = 0;
    } else {
        shared_counter[threadIdx.x] = 1;
    }
    __syncthreads();

    int tid = threadIdx.x % 2; // Introduce divergence
    if (tid < 1) { // Condition depends on per-thread value
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_counter[threadIdx.x] += shared_counter[threadIdx.x + s];
            }
            __syncthreads();
        }
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared_counter[0];
    }
}
