// task: Refine DoG keypoint location using 3D quadratic interpolation (float32)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* dog_values,
    float* interpolated_points,
    int num_points,
    float h) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) {
        return;
    }

    int i = idx / 3;
    int j = idx % 3;

    float x = interpolated_points[i];
    float y = interpolated_points[j];

    // Bounds checks
    int ix0 = floorf(x);
    int iy0 = floorf(y);
    if (ix0 < 1 || ix0 > num_points - 2 || iy0 < 1 || iy0 > num_points - 2) {
        return;
    }

    float dx = x - ix0;
    float dy = y - iy0;

    // Quadratic interpolation
    float a00 = dog_values[iy0 * num_points + ix0];
    float a01 = dog_values[iy0 * num_points + ix0 + 1];
    float a10 = dog_values[(iy0 + 1) * num_points + ix0]; // Out-of-bounds read here
    float a11 = dog_values[(iy0 + 1) * num_points + ix0 + 1];

    float interpolated_value =
        (1 - dx) * ((1 - dy) * a00 + dy * a10) +
        dx * ((1 - dy) * a01 + dy * a11);

    // Write the result back
    interpolated_points[num_points + idx] = interpolated_value;
}
