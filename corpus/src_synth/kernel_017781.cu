// task: Update a 2D potential field for path planning (Coulomb repulsion, float).
// injection_type: oob_write

// args:   field_data(inout): The 2D potential field to update.
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

#include <cuda_runtime.h>

__device__ float clamped(float value, float min_val, float max_val) {
    return fmaxf(fminf(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* field_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float new_value = 0.0f;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            const int nx = x + dx;
            const int ny = y + dy;

            // Out-of-bounds write vulnerability
            field_data[ny * width + nx] = new_value;
        }
    }

    field_data[y * width + x] = new_value;
}
