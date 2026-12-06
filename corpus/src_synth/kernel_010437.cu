// task: Standard Normal Probability Density Function (PDF) calculation (double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double norm_pdf(double x) {
    const double one_over_sqrt_2pi = 0.3989422804014327;
    return one_over_sqrt_2pi * exp(-0.5 * x * x);
}

extern "C" __global__ void kernel_entry(double* output, const double* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        atomicAdd(&output[idx], norm_pdf(input[idx])); // Change atomicAdd to plain write
    }
}
