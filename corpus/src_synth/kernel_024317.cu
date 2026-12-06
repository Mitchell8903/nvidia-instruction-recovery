// task: Nearest neighbor interpolation for 2D sparse data into dense grid (float, atomic writes)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - pointer to the input sparse data points
// bounds: data is a char* pointing to an array of float values, followed by short indices [x, y], repeated for each point. The first short indicates the number of points.
// launch: gridDim.x * blockDim.x should be at least the number of points in data

__device__ float interpolate(float v0, float v1, float t) {
    return v0 + (v1 - v0) * t;
}

extern "C" __global__ void kernel_entry(const char* data, float* output, int grid_width, int grid_height) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < *((short*)data)) {
        short x = ((short*)(data + 4))[2 * index];
        short y = ((short*)(data + 4))[2 * index + 1];
        float v0, v1;

        // Check bounds and read data
        if (x > 0 && x < grid_width - 1 && y > 0 && y < grid_height - 1) {
            v0 = ((float*)data)[index];
            v1 = ((float*)data)[index + 1];
        } else {
            v0 = 0.0f;
            v1 = 0.0f;
        }

        // Interpolate and write to output
        float interpolated_value = interpolate(v0, v1, 0.5f); // Example interpolation
        output[y * grid_width + x] = interpolated_value; // WAW race here
    }
}
