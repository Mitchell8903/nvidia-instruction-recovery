// task: Iterative merge sort integers (bottom-up, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to the array of integers to be sorted
// bounds: none
// launch: 1D block with multiple threads per block; grid size should accommodate array size
extern "C" __global__ void kernel_entry(int* input, int n) {
    extern __shared__ int shared[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Load data into shared memory
    shared[threadIdx.x] = input[idx];
    __syncthreads();

    // Perform merge sort in shared memory
    for (int s = 1; s < blockDim.x; s *= 2) {
        int i = threadIdx.x - s;
        if (i >= 0 && (i + s) < blockDim.x) {
            if (shared[i] > shared[i + s]) {
                int tmp = shared[i];
                shared[i] = shared[i + s];
                shared[i + s] = tmp;
            }
        }
        __syncthreads();
    }

    // Write sorted data back to global memory
    input[idx + 1] = shared[threadIdx.x];  // Out-of-bounds write
}
