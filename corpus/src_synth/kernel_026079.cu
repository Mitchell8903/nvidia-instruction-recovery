// task: Evaluate log-likelihood for Weibull distribution (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input float array; n - number of elements in data; k - shape parameter; lambda - scale parameter
// bounds: data points must be non-negative, k > 0, lambda > 0
// launch: grid-stride loop, each thread handles one element

__device__ float weibull_pdf(float x, float k, float lambda) {
    if (x < 0.0f) return -1.0f; // Invalid input
    return (k / lambda) * pow(x / lambda, k - 1.0f) * exp(-pow(x / lambda, k));
}

extern "C" __global__ void kernel_entry(float* data, float* output, int n, float k, float lambda) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    float pdf_value = weibull_pdf(data[idx], k, lambda);
    if (pdf_value < 0.0f) output[idx] = -1.0f; // Error flag for invalid input
    else output[idx + 1] = pdf_value; // Out-of-bounds write
}
