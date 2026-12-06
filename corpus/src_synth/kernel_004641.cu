// task: Sort `int` array using a segmented Radix sort on warp-level segments
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    // args:   input - unsorted array of integers, output - sorted array, n - number of elements
    // bounds: n must be a multiple of the warp size (32)
    // launch: gridDim.x * blockDim.x should equal or exceed n

    const int tid = threadIdx.x;
    const int wid = blockIdx.x;
    __shared__ int shared[32];

    if (tid <= n) {  // Out-of-bounds write here
        shared[tid] = input[tid];
        __syncthreads();
        
        // Sort the warp
        for (int s = 16; s > 0; s >>= 1) {
            if (tid + s < 32) {
                if (shared[tid] > shared[tid + s]) {
                    int temp = shared[tid];
                    shared[tid] = shared[tid + s];
                    shared[tid + s] = temp;
                }
            }
            __syncthreads();
        }

        output[wid * blockDim.x + tid] = shared[tid];
    }
}
