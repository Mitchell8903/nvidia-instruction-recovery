// task: Quadratic probing update (int key, int new_val) in shared memory table
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define TABLE_SIZE 128
#define PROBE_LIMIT 5

extern "C" __global__ void kernel_entry(int* table, int key, int new_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= TABLE_SIZE) return;

    __shared__ int shared_table[TABLE_SIZE];

    // Initialize shared memory
    shared_table[threadIdx.x] = table[idx];
    __syncthreads();

    int original_val = shared_table[threadIdx.x];
    if (original_val == key) {
        shared_table[threadIdx.x] = new_val;
    } else {
        for (int probe = 1; probe < PROBE_LIMIT; ++probe) {
            idx = (idx + probe * probe) % TABLE_SIZE;
            original_val = table[idx];
            if (original_val == key) {
                shared_table[threadIdx.x] = new_val;
                break;
            }
        }
    }

    // Write back to global memory
    table[idx] = shared_table[threadIdx.x];  // Remove __syncthreads()
}
