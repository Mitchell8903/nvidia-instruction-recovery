// task: Enforce joint limits for a revolute joint (float min_angle, max_angle, float current_angle, float max_impulse)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float min_angle, float max_angle, float current_angle, float max_impulse) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Enforce joint limits
    if (current_angle < min_angle) {
        current_angle = min_angle;
    } else if (current_angle > max_angle) {
        current_angle = max_angle;
    }

    // Clamp impulse to maximum allowed value
    if (max_impulse < 0.0f) {
        max_impulse = 0.0f; // Ensure max_impulse is non-negative
    }
}
