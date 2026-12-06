// task: Simulate `float` glacier velocity field using a shallow ice approximation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gridDimX: width of the glacier in grid points
// bounds: gridDimX must be positive
// launch: gridDimX * blockDim.x must not exceed maximum grid size
extern "C" __global__ void kernel_entry(int gridDimX, const float* iceThickness, const float* slope, float* velocity) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= gridDimX) return;

    float thickness = iceThickness[x];
    float localSlope = slope[x];

    // Calculate velocity using shallow ice approximation
    float velocity_x = -thickness * localSlope * 1e-3f; // Simplified for demonstration

    // WAW data race vulnerability introduced here:
    velocity[0] = velocity_x; // All threads write to the same address (velocity[0])
}
