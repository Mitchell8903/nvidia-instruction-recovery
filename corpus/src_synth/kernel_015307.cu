// task: Sort `int` particle IDs in `global memory` using a parallel odd-even transposition sort.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* ids, int n) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    int local_id = tid;
    int local_n = blockDim.x * gridDim.x;

    // Odd-even transposition sort
    for (int phase = 0; phase < 2; ++phase) {
        bool swap = (local_id % 2 == phase);
        if (swap && local_id + 1 < n) {
            int neighbor_id = local_id + 1;
            if (neighbor_id >= n) continue;

            __syncthreads();

            if (ids[local_id] > ids[neighbor_id]) {
                int temp = ids[local_id];
                ids[local_id] = ids[neighbor_id];
                ids[neighbor_id] = temp;
            }
        }

        __syncthreads(); // Removed to introduce WAR race
    }
}
