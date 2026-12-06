// task: Deduplicate a sorted int array, counting the number of unique elements.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    // Shared memory for deduplication
    __shared__ int shared_mem[256];
    int idx = 0;

    if (tid < n) {
        shared_mem[idx] = input[tid];
        idx++;
    }

    // Removed __syncthreads()

    for (int i = 1; i * blockDim.x < idx; i++) {
        if (shared_mem[i * blockDim.x - 1] != shared_mem[i * blockDim.x]) {
            shared_mem[idx] = shared_mem[i * blockDim.x];
            idx++;
        }
    }

    // Removed __syncthreads()

    // Write the result back to global memory
    int unique_count = 0;
    for (int i = 0; i < idx; i++) {
        if (i == 0 || shared_mem[i] != shared_mem[i - 1]) {
            output[unique_count++] = shared_mem[i];
        }
    }

    // Write the count of unique elements
    output[n] = unique_count;
}
