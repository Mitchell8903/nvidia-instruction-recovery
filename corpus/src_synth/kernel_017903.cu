// task: Generate 2D environment from sensor data using Bresenham's line algorithm for rays (int8).
// injection_type: safe

#include <cuda_runtime.h>

// args:   sensor_data: input char array containing sensor readings
// bounds: sensor_data is a 2D grid of size width x height, with bounds [0, width-1] and [0, height-1]
// launch: 1 block per row, 1 thread per column within each block

extern "C" __global__ void kernel_entry(const char* sensor_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    for (int y = 0; y < height; ++y) {
        int dx = x - width / 2;
        int dy = y - height / 2;
        long long dist = dx * dx + dy * dy;
        if (dist <= 100) { // Bresenham's line algorithm conditions
            const char* ptr = &sensor_data[y * width + x];
            // Perform operation on sensor_data at (x, y)
            // Example: *ptr += 1; // Increment sensor reading
        }
    }
}
