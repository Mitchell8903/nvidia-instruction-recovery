// task: Filter particles based on a property (e.g., remove outside bounds).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* positions - pointer to particle positions
//         int* properties  - pointer to particle properties
//         float minBound    - minimum bound for filtering
//         float maxBound    - maximum bound for filtering
// bounds: minBound < maxBound
// launch: grid-stride loop over all particles

extern "C" __global__ void kernel_entry(float* positions, int* properties, float minBound, float maxBound) {
    long long particleIndex = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (particleIndex >= gridDim.x * blockDim.x) return;

    // Bounds check for position
    float pos = positions[particleIndex]; // Read before write
    __syncthreads(); // Add synchronization barrier here
    if (pos < minBound || pos > maxBound) {
        properties[particleIndex] = 0; // Mark particle as out of bounds
    }
}
