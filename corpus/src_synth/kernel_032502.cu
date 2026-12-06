// task: Angle constraint update (float, constraint projection, iterative)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* angles, float* constraints, int n_angles, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_angles) return;

    float& angle = angles[idx];
    float& constraint = constraints[idx];

    while (abs(angle - constraint) > threshold) {
        if (angle < constraint) {
            angle += threshold; // Removed atomicAdd
        } else {
            angle -= threshold; // Removed atomicAdd
        }
        __syncthreads();
    }
}
