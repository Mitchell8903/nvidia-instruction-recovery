// task: Compute log-prior for kernel weights (float, Normal)
// injection_type: waw_data_race

#include <cuda_runtime.h>
#include <math.h>

// args:   weight_ptr - pointer to the array of weights
// bounds: weight_ptr points to a valid array of float elements with size >= gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x <= max number of threads per block (usually 1024)

__device__ float log_normal_pdf(float x, float mu, float sigma) {
    return -0.5f * log(2.0f * M_PI * sigma * sigma) - 0.5f * powf((x - mu) / sigma, 2.0f);
}

extern "C" __global__ void kernel_entry(float* weight_ptr, float* result, float mu, float sigma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float weight = weight_ptr[idx];
        result[idx] = log_normal_pdf(weight, mu, sigma);
    }
}
