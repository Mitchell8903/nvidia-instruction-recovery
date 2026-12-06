// task: Odd-Even Transposition sort with cooperative groups synchronization (N=256)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: pointer to array of integers, n: number of elements in the array
// bounds: n must be a multiple of 256
// launch: gridDim.x * blockDim.x must equal n

extern "C" __global__ void kernel_entry(int* data, int n) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    // Load data into shared memory
    __shared__ int shared_data[256];
    if (idx < n) {
        shared_data[tid] = data[idx];
    }
    
    // Introduce barrier divergence
    if (tid % 2 == 0) {
        __syncthreads();
    }

    // Odd-Even transposition sort within the block
    for (int i = 0; i < 8; ++i) { // log2(256)
        int even_idx = 2 * i;
        int odd_idx = 2 * i + 1;

        if (tid % 2 == 0 && idx + odd_idx < n) {
            if (shared_data[tid] > shared_data[tid + odd_idx]) {
                int temp = shared_data[tid];
                shared_data[tid] = shared_data[tid + odd_idx];
                shared_data[tid + odd_idx] = temp;
            }
        } else if (tid % 2 == 1 && idx + even_idx < n) {
            if (shared_data[tid] > shared_data[tid + even_idx]) {
                int temp = shared_data[tid];
                shared_data[tid] = shared_data[tid + even_idx];
                shared_data[tid + even_idx] = temp;
            }
        }
    }

    // Write back to global memory
    if (idx < n) {
        data[idx] = shared_data[tid];
    }
}
