// task: Update production priority (int, re-sort tasks, atomic updates).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int update_priority(int current_priority) {
    // Example operation to update priority atomically
    int new_priority = current_priority + 1;
    return new_priority;
}

extern "C" __global__ void kernel_entry(int* priorities, int num_tasks) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_tasks) {
        int old_priority = priorities[idx];
        // Missing __syncthreads() here
        int new_priority = update_priority(old_priority);
        priorities[idx] = new_priority;
    }
}
