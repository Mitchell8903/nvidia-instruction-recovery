// task: Reset an array of ant current positions to a start node (int).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_pos - pointer to the array of ant current positions (int)
// bounds: The size of the array must be known and passed as a launch parameter.
// launch: At least one block with enough threads to cover all elements in the array.

extern "C" __global__ void kernel_entry(int* d_pos) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int size = gridDim.x * blockDim.x;

    if (idx < size) {
        // Removed __syncthreads() to introduce WAR race
        d_pos[idx] = 0; // Assuming start node is represented by 0
    }
}
