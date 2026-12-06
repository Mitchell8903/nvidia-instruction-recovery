// task: FDM explicit scheme for a batch of 1D options, each with a different volatility (float).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float gaussian_pdf(float x) {
    return (1.0f / (sqrt(2.0f * M_PI))) * exp(-0.5f * x * x);
}

extern "C" __global__ void kernel_entry(
    const float* price_in, 
    const float* volatilities,
    float dt, 
    float dx, 
    int N, 
    float* result
) {
    long long idx = blockIdx.x;
    if (idx >= gridDim.x) return;

    __shared__ float s_price[1];
    s_price[0] = price_in[idx];
    __syncthreads();

    float sigma = volatilities[idx];
    for (int i = 1; i <= N; ++i) { // Change from < to <=
        float d1 = (log(s_price[0]) + (sigma * sigma / 2.0f) * dt) / (sigma * dx);
        float d2 = d1 - sigma * dx;
        float price_next = s_price[0] * exp(-gaussian_pdf(d1) * gaussian_pdf(d2));
        s_price[0] = price_next;
    }

    result[idx] = s_price[0];
}
