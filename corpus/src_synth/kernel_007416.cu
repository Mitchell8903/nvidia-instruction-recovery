// task: Calculate the thermal boundary layer thickness (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   temperature_field: float*, 2D array of temperatures [rows][cols]
// bounds: rows > 0, cols > 0
// launch: gridDim.x * blockDim.x == rows, gridDim.y * blockDim.y == cols

__device__ float calculate_distance(float t1, float t2) {
    return fabsf(t1 - t2);
}

extern "C" __global__ void kernel_entry(float* temperature_field, float* output, int rows, int cols) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= cols || y < 0 || y >= rows) return;

    float boundary_layer_thickness = 0.0f;

    // Grid-stride loop to find the boundary layer thickness
    for (int i = -1; i <= 2; ++i) { // Change from i <= 1 to i <= 2
        int nx = x + i;
        if (nx < 0 || nx >= cols) continue;

        for (int j = -1; j <= 2; ++j) { // Change from j <= 1 to j <= 2
            int ny = y + j;
            if (ny < 0 || ny >= rows) continue;

            float distance = calculate_distance(temperature_field[y * cols + x], temperature_field[ny * cols + nx]);
            boundary_layer_thickness += distance;
        }
    }

    // Average the distances to get a single value for the boundary layer thickness
    output[y * cols + x] = boundary_layer_thickness / 9.0f; // 3x3 grid around each point

    __syncthreads();
}
