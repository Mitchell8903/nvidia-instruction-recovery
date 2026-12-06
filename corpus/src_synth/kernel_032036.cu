// task: Simulate pedestrian-vehicle interactions at crossings (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pedestrians: pointer to int array of pedestrian IDs
// bounds: pedestrians is a valid pointer to an array of n_pedestrians integers, where 0 <= n_pedestrians <= 1024
// launch: at least one block with enough threads to cover all pedestrians

__device__ void updatePedestrian(int *pedestrians, int pedestrianId) {
    // Simulate pedestrian interaction logic here
    // For example, change pedestrian direction based on traffic conditions
}

extern "C" __global__ void kernel_entry(int *pedestrians) {
    int pedestrianId = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (pedestrianId >= 1024) return; // Bounds check
    
    updatePedestrian(pedestrians, pedestrianId); // Original line
}
