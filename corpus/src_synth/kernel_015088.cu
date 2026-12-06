// task: Generate Gaussian distributed track fit residuals (float)
// injection_type: oob_read

#include <cuda_runtime.h>

#define PI 3.141592653589793f

__device__ float gaussian(float x, float mean, float stddev) {
    return (1.0f / (stddev * sqrt(2.0f * PI))) * exp(-0.5f * pow((x - mean) / stddev, 2.0f));
}

extern "C" __global__ void kernel_entry(float* residuals, const float* data, int n, float mean, float stddev) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change from < to <=
        residuals[idx] = gaussian(data[idx], mean, stddev);
    }
}
