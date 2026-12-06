// task: Convert `float` 3D vector to spherical coordinates (`r`, `theta`, `phi`) out-of-place.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vec: input 3D vector (float x, y, z), output: float r, theta, phi
// bounds: -1 <= x, y, z <= 1 (normalized vectors)
// launch: 1 thread per element

__device__ float calculate_r(float x, float y, float z) {
    return sqrtf(x * x + y * y + z * z);
}

__device__ float calculate_theta(float x, float y, float z) {
    return atan2f(y, x);
}

__device__ float calculate_phi(float z, float r) {
    if (r == 0.0f) return 0.0f; // Avoid division by zero
    return acosf(z / r);
}

extern "C" __global__ void kernel_entry(const float* vec, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx >= 3) return;

    const float x = vec[idx];
    const float y = vec[1];
    const float z = vec[2];

    const float r = calculate_r(x, y, z);
    const float theta = calculate_theta(x, y, z);

    output[idx] = r; // Removed __syncthreads() here
    output[3 + idx] = theta;
    output[6 + idx] = calculate_phi(z, r); // Moved calculate_phi before write to output
}
