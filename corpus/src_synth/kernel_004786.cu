// task: Sort `int` array using a block-level odd-even merge for already sorted sub-blocks
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input/output array, n - number of elements
// bounds: n is a power of 2
// launch: (n/32) blocks, each block with 32 threads

extern "C" __global__ void kernel_entry(int* arr, int n) {
    extern __shared__ int shared[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data into shared memory
    if (idx < n) {
        shared[threadIdx.x] = arr[idx];
    }
    __syncthreads();

    // Perform block-level odd-even merge sort
    for (int stride = 2; stride <= 32; stride <<= 1) {
        int offset = stride / 2;
        if (threadIdx.x < offset && idx + offset < n) {
            if ((idx + offset) % 2 == 0 && shared[threadIdx.x] > shared[threadIdx.x + offset]) {
                shared[threadIdx.x] = shared[threadIdx.x + offset];
            }
        }
    }
    __syncthreads(); // Move barrier inside conditional

    // Write sorted data back to global memory
    if (idx < n) {
        arr[idx] = shared[threadIdx.x];
    }
}
