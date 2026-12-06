// task: Update path guiding spatial data structure (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *data, int n_points, float step_size, float *output_path
// bounds: n_points > 0, data points are valid floats, output_path has enough space
// launch: grid-stride loop over points

__device__ float getDistance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float *data, int n_points, float step_size, float *output_path) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    float x = data[idx * 2];
    float y = data[idx * 2 + 1];

    float next_x = x + step_size;
    float next_y = y;

    // Bounds check
    if (next_x < 0 || next_x > 1 || next_y < 0 || next_y > 1) {
        output_path[idx] = -1; // Indicate out-of-bounds
        return;
    }

    output_path[idx * 2] = next_x;
    output_path[idx * 2 + 1] = next_y;
}
