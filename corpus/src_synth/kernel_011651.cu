// task: Linear probing update (long long key, double new_val) using atomicCAS
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void updateEntry(long long* table, double* values, long long key, double new_val) {
    const int tid = threadIdx.x;
    for (int i = tid; i >= 0; i -= blockDim.x) {
        if (table[i] == key) {
            values[i + 1] = new_val; // out-of-bounds read
            return;
        }
    }
}

extern "C" __global__ void kernel_entry(long long* table, double* values, long long key, double new_val) {
    updateEntry(table, values, key, new_val);
}
