// task: Polyphase resampling (float, upsampling using shared memory for filter coefficients)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float* - input signal buffer
//         output: float* - output signal buffer
//         coeffs: float* - filter coefficients
//         N: int - number of elements in input
//         M: int - upsampling factor
//         K: int - number of filter coefficients
// bounds: 0 <= i < N, 0 <= j < M * N
// launch: gridDim.x = (M * N + blockDim.x - 1) / blockDim.x, blockDim.x >= 1

__device__ float interpolate(float x, const float* coeffs, int K) {
    x *= K;
    int idx = static_cast<int>(x);
    if (idx < 0 || idx >= K - 1) return 0.0f;
    float t = x - idx;
    return coeffs[idx] * (1.0f - t) + coeffs[idx + 1] * t;
}

extern "C" __global__ void kernel_entry(float* input, float* output, const float* coeffs, int N, int M, int K) {
    extern __shared__ float shared_coeffs[];

    // Load coefficients into shared memory
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        shared_coeffs[k] = coeffs[k];
    }
    __syncthreads();

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    float sum = 0.0f;
    for (int n = -K / 2; n <= K / 2; ++n) {
        int i = static_cast<int>(idx / M + n);
        if (i < 0 || i >= N) continue;
        float x = idx % M - n * M;
        sum += interpolate(x, shared_coeffs, K) * input[i];
    }

    output[idx] = sum; // Race condition introduced here
}
