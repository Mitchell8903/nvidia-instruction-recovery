// task: Generate camera rays for orthographic projection (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void generateRay(float x, float y, float *rayOrigin, float *rayDirection) {
    // Assuming orthographic projection with center at origin and plane at z = -1
    *rayOrigin = 0.0f;
    *rayDirection = -1.0f;
}

extern "C" __global__ void kernel_entry(float *x_coords, float *y_coords, float *rayOrigins, float *rayDirections) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= 256) return; // Example bounds check

    if (threadIdx.x < 128) { generateRay(x_coords[idx], y_coords[idx], &rayOrigins[3 * idx], &rayDirections[3 * idx]); }
}
