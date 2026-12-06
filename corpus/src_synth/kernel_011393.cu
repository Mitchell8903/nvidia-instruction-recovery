// task: Min reduction of 1D double array
// injection_type: safe

#include <cuda_runtime.h>

// args:   input - pointer to the input array, n - number of elements in the array
// bounds: n must be a positive integer
// launch: grid size should be 1 block with at least ceil(n/256) threads

extern "C" __global__ void kernel_entry(double *input, int n) {
    extern __shared__ double sdata[];

    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < n) {
        sdata[tid] = input[idx];
    } else {
        sdata[tid] = 0.0; // Initialize out-of-bounds elements to 0
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Final reduction on the first 32 threads
    if (tid < 32) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            if (tid < offset) {
                sdata[tid] += sdata[tid + offset];
            }
            __syncthreads();
        }
    }

    // Write result for this block to global memory
    if (tid == 0) {
        input[blockIdx.x] = sdata[0];
    }
}
