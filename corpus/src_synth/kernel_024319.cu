// task: Inverse Distance Weighting 2D interpolation with variable power exponent (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input array of values at known points (x, y)
//         x_coords: x coordinates of known points
//         y_coords: y coordinates of known points
//         n_points: number of known points
//         xi: x coordinate of interpolation point
//         yi: y coordinate of interpolation point
//         exponent: power exponent for distance weighting
// bounds: 0 <= i < n_points, data and coords are valid pointers
// launch: grid-stride loop with block size 1

extern "C" __global__ void kernel_entry(
    const float* data,
    const float* x_coords,
    const float* y_coords,
    int n_points,
    float xi,
    float yi,
    float exponent,
    float* result
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only one thread should execute

    float sum_weights = 0.0f;
    float interpolated_value = 0.0f;

    for (int i = 0; i <= n_points; ++i) { // Out-of-bounds write here
        const float dx = x_coords[i] - xi;
        const float dy = y_coords[i] - yi;
        const float distance_squared = dx * dx + dy * dy;
        if (distance_squared == 0.0f) continue; // Avoid division by zero

        const float weight = pow(distance_squared, -exponent);
        sum_weights += weight;
        interpolated_value += data[i] * weight;
    }

    __syncthreads();

    if (sum_weights > 0.0f) {
        result[0] = interpolated_value / sum_weights;
    } else {
        result[0] = 0.0f; // Handle case where no points are within the grid
    }
}
