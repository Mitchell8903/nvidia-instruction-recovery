// task: Evaluate Gaussian density distribution on a grid (float, exponential).
// injection_type: divergent_thread

#include <cuda_runtime.h>
#define PI 3.141592653589793f

// args:   input_data[grid_size] - input float data to apply Gaussian distribution
// bounds: grid_size > 0
// launch: gridDim.x * blockDim.x >= grid_size
extern "C" __global__ void kernel_entry(float* output, const float* input_data, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(grid_size)) return;

    // Initialize shared memory for Gaussian distribution parameters
    __shared__ float sigma;
    if (threadIdx.x == 0) sigma = 1.0f; // Example value, can be modified
    __syncthreads();

    // Calculate Gaussian density
    float x = input_data[idx];
    float exponent = -x * x / (2.0f * sigma * sigma);
    output[idx] = exp(exponent) / (sigma * sqrt(2.0f * PI));

    if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
}
