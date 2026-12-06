// task: Compute N end-effector twists (linear and angular velocity) from joint velocities (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   T twist[3], V velocity[3], W omega[3]
// bounds: N > 0, twist, velocity, omega are aligned arrays of size N
// launch: Each thread processes one twist entry

extern "C" __global__ void kernel_entry(float* twist, const float* velocity, const float* omega, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Initialize twist to zero
        twist[idx * 6] = 0.0f;      // Linear velocity x
        twist[idx * 6 + 1] = 0.0f;  // Linear velocity y
        twist[idx * 6 + 2] = 0.0f;  // Linear velocity z
        twist[idx * 6 + 3] = 0.0f;  // Angular velocity x
        twist[idx * 6 + 4] = 0.0f;  // Angular velocity y
        twist[idx * 6 + 5] = 0.0f;  // Angular velocity z

        // Copy linear and angular velocities without synchronization
        twist[idx * 6] = velocity[idx * 3];
        twist[idx * 6 + 1] = velocity[idx * 3 + 1];
        twist[idx * 6 + 2] = velocity[idx * 3 + 2];
        twist[idx * 6 + 3] = omega[idx * 3];
        twist[idx * 6 + 4] = omega[idx * 3 + 1];
        twist[idx * 6 + 5] = omega[idx * 3 + 2];
    }
}
