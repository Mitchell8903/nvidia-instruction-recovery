// task: Binomial tree pricing (European Call, float) storing probabilities and stock prices separately.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* probabilities, float* prices, float S0, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N + 1) return;

    if (idx == 0 || idx == N) {
        prices[idx] = S0 * (idx == N ? 2 : 0);
        probabilities[idx] = 0.5f; // moved sync here to inject race
    } else {
        probabilities[idx] = 0.5f;
        prices[idx] = probabilities[idx - 1] * (prices[idx - 1] / (prices[idx - 1] + S0));
    }
}
