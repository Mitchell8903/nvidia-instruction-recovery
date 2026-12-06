// task: Evaluate logarithmic regression model (y = A + B * log(x)) for float data.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input data points as floats, y - output regression results as floats, A - intercept, B - slope
// bounds: x > 0, grid size matches block size for equal distribution of elements across threads
// launch: gridDim.x * blockDim.x = number_of_elements

__device__ float log_safe(float value) {
    if (value <= 0.0f) {
        return 0.0f; // Avoid taking the log of non-positive numbers
    }
    return log(value);
}

extern "C" __global__ void kernel_entry(const float* x, float* y, float A, float B) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float input_x = x[idx];
        float result = A + B * log_safe(input_x);
        y[idx] = result; // Vulnerability: out-of-bounds write
        y[idx + 1] = result; // Introduce oob_write here
    }
}
