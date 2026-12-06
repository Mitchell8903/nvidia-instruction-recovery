// task: Linear probing lookup (int key) with warp-level coordination
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* key, int* table, int size) {
    const unsigned int tid = threadIdx.x;
    const unsigned int bid = blockIdx.x;
    const unsigned int gid = bid * blockDim.x + tid;

    if (gid >= size) return;

    __shared__ int shared_table[32];

    // Load data to shared memory
    if (tid < 32 && gid < size) {
        shared_table[tid] = table[gid];
    }
    __syncthreads();

    bool found = false;
    unsigned int probe_index = gid;

    while (!found) {
        if (shared_table[probe_index & 31] == *key) {
            found = true;
            break;
        }

        // Linear probing
        probe_index++;
        if (probe_index >= size) return;
    }

    // Store result in global memory - WAW race introduced here
    table[gid] = gid;  // Replace with a non-atomic write
}
