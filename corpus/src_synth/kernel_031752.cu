// task: Resynchronization procedure simulation (generator angle matching, double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_generator_angles: generator angles [0, 2*pi]
// bounds: gridDim.x * blockDim.x <= number of generator angles
// launch: one block per generator angle

__device__ double clamp(double value, double min, double max) {
    return fmax(min, fmin(value, max));
}

extern "C" __global__ void kernel_entry(const double* d_generator_angles, double* d_matched_angles, const double target_angle) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double angle = d_generator_angles[idx];
    double clamped_angle = clamp(angle, 0.0, 2.0 * M_PI);
    double distance = fabs(clamped_angle - target_angle);

    if (distance > M_PI) {
        distance = 2.0 * M_PI - distance;
    }

    // Injected WAW data race
    d_matched_angles[0] = clamped_angle; // Removed conditional check and replaced with non-atomic write to the same address
}
