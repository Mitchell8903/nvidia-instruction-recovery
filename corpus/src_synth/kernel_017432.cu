// task: Estimate robot pose from N sensor measurements using FK (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   n_measurements - number of sensor measurements (int)
//         sensor_data  - array of sensor measurements (float*)
//         transform    - output array for robot pose transforms (float*)
// bounds: n_measurements > 0
// launch: grid-stride loop, no shared memory

__device__ float compute_transform(int measurement_id, const float* sensor_data) {
    // Placeholder for FK computation using sensor data
    return sensor_data[measurement_id];
}

extern "C" __global__ void kernel_entry(int n_measurements, const float* sensor_data, float* transform) {
    int measurement_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (measurement_id >= n_measurements) return;

    float current_transform = compute_transform(measurement_id, sensor_data);
    // Inject WAW data race by removing atomic protection
    transform[measurement_id] = current_transform;  // Removed atomicAdd
}
