// task: Perform a 1D DCT (Discrete Cosine Transform) type II on `float` data
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float dct2_coeff(int k, int n) {
    if (k == 0)
        return 1.0f / sqrt(2.0f);
    else
        return cos(k * M_PI * (2 * blockIdx.x + 1) / (2 * n));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N)
        return;

    // WAW race injection: remove the atomicAdd and replace with a plain write
    output[idx] = 0.0f; // Non-atomic write instead of atomicAdd

    for (int k = 0; k < N / 2; ++k) {
        int i = idx + k * blockDim.x;
        output[idx] += input[i] * dct2_coeff(k, N); // Multiple threads will write to the same address
    }
}
