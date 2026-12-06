// task: Compute N robot base accelerations from IMU data (mobile robots) (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* imu_data - input IMU data array
// bounds: each robot has 6 IMU measurements (3 for acceleration, 3 for orientation)
// launch: threadsPerBlock = 256, maxBlocks = gridDim.x * gridDim.y * gridDim.z

extern "C" __global__ void kernel_entry(float* imu_data, float* accelerations) {
    const int robot_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int measurement_stride = 6;

    if (robot_id >= gridDim.x * blockDim.x) return;

    // bounds-checking
    if (imu_data == nullptr || accelerations == nullptr) return;
    if (measurement_stride != 6) return;

    __shared__ float s_imu_data[256][6];
    s_imu_data[threadIdx.y][threadIdx.x] = imu_data[robot_id * measurement_stride + threadIdx.y * 3 + threadIdx.x]; // out-of-bounds read
    __syncthreads();

    // compute acceleration (example: simple average of IMU measurements)
    float avg_acceleration = 0.0f;
    for (int i = 0; i < 3; ++i) {
        avg_acceleration += s_imu_data[threadIdx.y][threadIdx.x + i];
    }
    avg_acceleration /= 3.0f;

    // store result
    accelerations[robot_id] = avg_acceleration;
}
