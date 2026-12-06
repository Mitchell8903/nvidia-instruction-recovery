// task: Compute N robot base-frame poses from odometry and IMU data (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   N - number of robots (int)
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(int N, float* odometry, float* imu_data, float* poses) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Example operation: compute pose as the average of odometry and IMU data
    poses[idx] = odometry[idx];  // Injection: remove atomicity
}
