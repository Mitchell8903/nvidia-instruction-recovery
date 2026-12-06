// task: Radial Basis Function interpolation 1D (Gaussian basis, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input float value to interpolate
// bounds: x is within the range of known data points
// launch: grid-stride loop over x values; blocks and threads may not overlap

extern "C" __global__ void kernel_entry(float* output, const float* x_values, const float* y_values, int num_points, float x) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1024) { // Assuming max thread count is 1024
        float result = 0.0f;
        for (int i = 0; i < num_points; ++i) {
            float diff = x_values[i] - x;
            float exp_term = -diff * diff / 2.0f;
            result += y_values[i] * exp_term;
        }
        output[idx] = result; // Removed __syncthreads() here
    }
}
