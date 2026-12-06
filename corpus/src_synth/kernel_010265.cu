// task: Black-Scholes European put price (half precision).
// injection_type: oob_write

#include <cuda_runtime.h>

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

__device__ float fmaxf(float a, float b) {
    return a > b ? a : b;
}

__device__ float fminf(float a, float b) {
    return a < b ? a : b;
}

__device__ float powf(float base, int exponent) {
    float result = 1.0f;
    for (int i = 0; i < exponent; ++i) {
        result *= base;
    }
    return result;
}

extern "C" __global__ void kernel_entry(
    char* d_output,
    const char* d_input,
    int* d_indices,
    float* d_params,
    int N
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N) return;

    const float S = ((const float*)d_input)[0];
    const float K = ((const float*)d_input)[1];
    const float T = ((const float*)d_input)[2];
    const float r = ((const float*)d_input)[3];
    const float sigma = ((const float*)d_input)[4];

    float d1 = (log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrtf(T));
    float d2 = d1 - sigma * sqrtf(T);

    float N_d1 = 0.5f + 0.5f * erf(d1 / 1.41421356237);
    float N_d2 = 0.5f + 0.5f * erf(d2 / 1.41421356237);

    float put_price = K * expf(-r * T) * (1.0f - N_d2) - S * (N_d1 - 1.0f);
    
    ((float*)d_output)[index + 1] = put_price; // Out-of-bounds write
}
