// task: Concurrent hash table (int key, int val) using global locks per bucket for chaining
// injection_type: war_data_race

#include <cuda_runtime.h>

#define BUCKETS 128
#define LOCKED -1
#define EMPTY 0

__device__ __inline__ bool acquire_lock(int* lock, int index) {
    if (atomicCAS(lock + index, EMPTY, 0) == EMPTY)
        return true;
    return false;
}

__device__ __inline__ void release_lock(int* lock, int index) {
    atomicExch(lock + index, EMPTY);
}

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* locks, int* output_keys, int* output_vals, int num_entries) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_size = gridDim.x * blockDim.x;

    for (int i = tid; i < num_entries; i += grid_size) {
        int key = keys[i];
        int val = vals[i];

        int index = key % BUCKETS;
        if (acquire_lock(locks, index)) {
            // Chaining
            int current_index = index;
            while (keys[current_index] != EMPTY && keys[current_index] != LOCKED) {
                current_index++;
                if (current_index >= BUCKETS) {
                    release_lock(locks, index);
                    return;  // Handle overflow by releasing the lock and exiting
                }
            }

            if (keys[current_index] == EMPTY) {
                keys[current_index] = key;
                vals[current_index] = val;
            } else {
                output_keys[i] = key;
                output_vals[i] = val;
            }
        } else {
            // Handle contention by storing to a different location
            output_keys[i] = key;
            output_vals[i] = val;
        }

        release_lock(locks, index);  // Missing __syncthreads() here
    }
}
