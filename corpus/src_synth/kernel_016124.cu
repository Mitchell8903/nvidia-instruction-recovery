// task: Apply 2D explicit advection of a tracer on a curvilinear grid (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input/output tracer values on the curvilinear grid
// bounds: 0 <= i, j < width, height
// launch: width * height threads per block

__device__ float interpolate(float* data, int w, int i, int j) {
    if (i == 0 || i == w-1 || j == 0 || j == w-1) return 0.0f; // Boundary condition
    return data[i*w + j];
}

extern "C" __global__ void kernel_entry(float* data, float* velocities, int width, int height) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= width || j >= height) return; // Bounds check

    float u = interpolate(velocities, width, i, j);
    float v = interpolate(velocities, width, i, j);

    float new_value = 0.0f;
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            if (i + di >= 0 && i + di < width && j + dj >= 0 && j + dj < height) {
                new_value += data[(i + di)*width + (j + dj)] * u * v;
            }
        }
    }

    data[i*width + j] = new_value; // Apply advection
}
