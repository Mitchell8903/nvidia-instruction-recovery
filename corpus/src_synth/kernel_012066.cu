// task: Deduplicate a sorted int array and return the count of unique elements.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    extern __shared__ int shared[];
    int tid = threadIdx.x;
    int pos = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with bounds check
    if (pos < n) {
        shared[tid] = input[pos];
    } else {
        shared[tid] = INT_MAX; // Sentinel value for out of bounds
    }
    __syncthreads();

    int count = 1;
    for (int i = 1; i < blockDim.x; ++i) {
        if (shared[i] != shared[i - 1]) {
            count++;
        }
    }

    if (tid == 0) {
        output[blockIdx.x] = count;
    }
}
