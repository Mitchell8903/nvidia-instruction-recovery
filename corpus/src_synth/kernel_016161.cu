// task: Compute 2D surface friction velocity (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   u: float* - input array of x-velocity components
// bounds: u is a 2D array with dimensions width x height
// launch: gridDim.x * blockDim.x >= width and gridDim.y * blockDim.y >= height

__device__ float computeFrictionVelocity(float u, float v) {
    return sqrtf(u * u + v * v);
}

extern "C" __global__ void kernel_entry(float* u, float* friction_velocity, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;
        float u_val = u[idx];
        friction_velocity[idx] = computeFrictionVelocity(u_val, 0.0f); // Assuming no y-velocity component
    }
}
