// task: Quadratic probing concurrent lookup (int key) with memory barriers
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   key - int, the key to look up
// bounds: gridDim.x * blockDim.x must be a power of 2
// launch: one block per thread

extern "C" __global__ void kernel_entry(int* keys, int* values, int key) {
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * blockDim.x + tid;

    int index = tid;
    do {
        if (keys[index] == key) {
            // Found the key, return the value
            __syncthreads();  // Move this barrier before the write
            values[tid] = values[index];
            __syncthreads();
            return;
        }
        index = (index + 1) % blockDim.x;
    } while (index != tid);

    // Key not found, set output to a sentinel value
    values[tid] = -1;
    __syncthreads();
}
