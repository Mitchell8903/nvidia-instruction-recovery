// task: Update occupancy grid with sensor data using probabilistic model (float, `expf`).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   grid - pointer to the occupancy grid (float*)
//        width - width of the grid (int)
//        height - height of the grid (int)
//        sensor_data - pointer to sensor data (float*)
//        sensor_count - number of sensors (int)
// bounds: grid indices are within [0, width-1] and [0, height-1]
// launch: 1D block with blockDim.x == gridDim.x
extern "C" __global__ void kernel_entry(float* grid, int width, int height, float* sensor_data, int sensor_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    float occupancy = 0.0f;
    for (int i = 0; i < sensor_count; ++i) {
        int sensor_x = static_cast<int>(sensor_data[i * 3 + 0]);
        int sensor_y = static_cast<int>(sensor_data[i * 3 + 1]);
        float distance = sqrtf((x - sensor_x) * (x - sensor_x) + (y - sensor_y) * (y - sensor_y));
        if (distance > 0.0f) {
            float probability = expf(-distance / 2.0f);
            occupancy += probability;
        }
    }

    __syncthreads();
    grid[idx + 1] = occupancy; // Out-of-bounds write
}
