// task: Cuckoo hashing (2-way) update (int key, int new_val) with atomicCAS
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* table1, int* table2, int key, int new_val) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 2) return;

    __shared__ int shared_table[2];

    if (threadIdx.x == 0) {
        shared_table[0] = atomicCAS(&table1[index], key, new_val);
        shared_table[1] = atomicCAS(&table2[index], key, new_val);
    }
    // Removed the synchronization barrier here
    // __syncthreads();

    if (shared_table[0] != key && shared_table[1] != key) {
        // Handle collision or update failure
    }
}
