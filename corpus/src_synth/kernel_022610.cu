// task: Evaluate path feasibility against capacity constraints (VRP, double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   int *path - input path indices, float *capacity - node capacities, float capacity_limit - total capacity limit
// bounds: path length is at most 1024, capacity values are non-negative, capacity_limit is positive
// launch: grid stride loop, block size of 32 threads

extern "C" __global__ void kernel_entry(int *path, float *capacity, float capacity_limit) {
    extern __shared__ float shared_capacity[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    if (tid < 1024) {
        shared_capacity[tid] = 0.0f;
    }
    __syncthreads();

    if (gid < 1023) {
        int node = path[gid];
        float current_capacity = shared_capacity[tid] + capacity[node];

        if (current_capacity > capacity_limit) {
            // Mark the path as infeasible
            path[gid + 1] = -1;
        }

        // Introduce barrier divergence
        if (tid < 32) { __syncthreads(); } // Only first half of threads wait at the barrier

        if (gid == 0) {
            shared_capacity[0] += current_capacity;
        }
    }
}
