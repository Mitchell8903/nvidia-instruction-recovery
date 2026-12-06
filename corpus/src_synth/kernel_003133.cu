// task: Perform atomic maximum on ray hit distance (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* distances, float max_distance) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    distances[idx] = max_distance; // Injected WAW race
}
