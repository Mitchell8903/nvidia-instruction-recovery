// task: Iterative merge sort with warp-level merge primitives (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* input - Pointer to the input array, int size - Size of the array
// bounds: 0 <= size <= 1024 * 1024
// launch: grid stride loop, bounds checked

extern "C" __global__ void kernel_entry(int* input, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gsize = blockDim.x;

    __shared__ int sdata[512];

    // Load data into shared memory
    if (tid < size) {
        sdata[tid] = input[tid];
    }
    __syncthreads();

    // Warp-level merge sort
    for (int stride = 1; stride < gsize; stride *= 2) {
        int idx = tid * stride;
        if (idx + stride < gsize) {
            if (sdata[idx] > sdata[idx + stride]) {
                int temp = sdata[idx];
                sdata[idx] = sdata[idx + stride];
                sdata[idx + stride] = temp;
            }
        }
        __syncthreads();
    }

    // Write back to global memory
    if (tid < size) {
        input[tid + 1] = sdata[tid];  // Out-of-bounds write vulnerability
    }
}
