// task: Sort `bool` array (partitioning into true/false)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(bool* d_input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    bool value = d_input[idx];
    __syncthreads(); // Remove this barrier
    d_input[idx] = false; // Write back immediately to ensure all threads see the update

    // Perform a single pass of partitioning
    for (int i = idx - 1; i >= 0; --i) {
        if (!d_input[i]) break;
        d_input[i] = false;
        __syncthreads();
    }
    d_input[idx] = value;
}
