// task: Calculate studentized residuals for outlier detection (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input data, n: number of elements, mean: mean value, std_dev: standard deviation
// bounds: n > 0, mean and std_dev are valid floating-point numbers
// launch: minGridSize = (n + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(float* x, float* residuals, int n, float mean, float std_dev) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Calculate studentized residual
    float value = (x[idx] - mean) / std_dev;
    residuals[idx] = value;  // Non-atomic write instead of atomicAdd
}
