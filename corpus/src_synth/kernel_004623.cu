// task: Sort `int` array on device using `__ballot_sync` for partitioning (experimental)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input array to sort, out: output array after sorting, size: number of elements in the array
// bounds: size > 0, power of two for simplicity
// launch: block size = log2(size), grid size = 1

extern "C" __global__ void kernel_entry(int* in, int* out, int size) {
    __shared__ int shared[32];
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        shared[threadIdx.x] = in[idx];
    } else {
        shared[threadIdx.x] = INT_MAX; // Initialize to a value greater than any possible integer
    }
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        int mask = __ballot_sync(0xffffffff, threadIdx.x >= s);
        if ((threadIdx.x & (s - 1)) == 0) {
            shared[threadIdx.x] = min(shared[threadIdx.x], shared[threadIdx.x + s]);
        }
        if (threadIdx.x < blockDim.x / 2) { __syncthreads(); } // Divergent barrier
    }

    out[idx] = shared[0];
}
