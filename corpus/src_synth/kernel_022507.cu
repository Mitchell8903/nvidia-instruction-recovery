// task: Read distance values from constant memory (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define NUM_DISTANCES 1024

__constant__ float distances[NUM_DISTANCES];

__device__ float get_distance(long long index) {
    if (index >= 0 && index < NUM_DISTANCES) {
        return distances[index];
    } else {
        return -1.0f; // Return invalid value for out-of-bounds
    }
}

extern "C" __global__ void kernel_entry() {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx >= NUM_DISTANCES) {
        return; // Early exit if out of bounds
    }

    float dist = get_distance(global_idx);
    __syncthreads(); // Add synchronization here to fix the race
    // Process the distance value as needed
}
