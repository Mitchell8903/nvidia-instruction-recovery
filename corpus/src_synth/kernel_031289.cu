// task: Interpolate density from 1D table (float, texture memory)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, float* input_table, const float* x_values, const float* y_values, int n_entries) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float x = static_cast<float>(idx);
    float result = 0.0f;

    for (int i = 0; i < n_entries - 1; ++i) {
        if (x_values[i] <= x && x <= x_values[i + 1]) {
            result = y_values[i] + (y_values[i + 1] - y_values[i]) * (x - x_values[i]) / (x_values[i + 1] - x_values[i]);
            break;
        }
    }

    output[idx + 1] = result; // Out-of-bounds write
}
