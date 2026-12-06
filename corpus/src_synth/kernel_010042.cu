// task: Calculate lookback call option payoff (float) using maximum price along path.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float max_path(const float* S, int start_idx, int end_idx) {
    float max_price = S[start_idx];
    for (int i = start_idx + 1; i <= end_idx; ++i) {
        if (S[i] > max_price) {
            max_price = S[i];
        }
    }
    return max_price;
}

extern "C" __global__ void kernel_entry(float* payoff, const float* S, int T, float K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T) {
        float max_price = max_path(S, 0, idx);
        __syncthreads(); // Add synchronization here
        payoff[idx] = max_price - K;
        if (payoff[idx] < 0.0f) {
            payoff[idx] = 0.0f;
        }
    }
}
