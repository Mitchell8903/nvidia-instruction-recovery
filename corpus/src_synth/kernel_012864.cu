// task: Global max reduction of int vector using shared memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data (input int vector), n (number of elements)
// bounds: n > 0, data pointer valid for n elements
// launch: grid-stride loop, single block

extern "C" __global__ void kernel_entry(int* data, int* result, int n) {
    extern __shared__ int sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = data[i];
    } else {
        sdata[tid] = INT_MIN; // Initialize to smallest possible value
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) { // Add condition to diverge the barrier
            sdata[tid] = max(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        result[blockIdx.x] = sdata[0];
    }
}
