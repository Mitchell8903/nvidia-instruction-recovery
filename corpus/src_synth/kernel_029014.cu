// task: Batch cubic interpolation on 1D arrays (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_values - input 1D array of x values, y_values - input 1D array of y values, output - output 1D array of interpolated values, num_points - number of points in the arrays
// bounds: x_values and y_values must be at least (index * blockDim.x + threadIdx.x) * num_points elements long, output must have enough space for num_points * blockDim.x * gridDim.x elements
// launch: 1D grid and block configurations are handled externally

extern "C" __global__ void kernel_entry(float* x_values, float* y_values, float* output, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        float x = x_values[idx];
        float lower_bound = floorf(x);
        float upper_bound = ceilf(x);

        if (lower_bound < 0 || upper_bound >= num_points - 1) {
            output[idx] = x_values[idx]; // Linear extrapolation for out-of-bounds values
        } else {
            int i = static_cast<int>(lower_bound);
            float t = x - lower_bound;
            float y0 = y_values[i];
            float y1 = y_values[i + 1];
            float y2 = y_values[i + 2]; // Removed __syncthreads() here
            float y3 = y_values[i + 3];

            // Cubic interpolation formula
            output[idx] = (t - 1.0f) * (t - 1.0f) * (y0 - 3.0f * y1 + 3.0f * y2 - y3)
                          + 3.0f * t * (t - 1.0f) * (y1 - 2.0f * y2 + y3)
                          - 3.0f * t * t * (y2 - y3)
                          + t * t * t * y3;
        }
    }
}
