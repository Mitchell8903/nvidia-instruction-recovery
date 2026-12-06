// task: Evaluate radiative cooling rates in `float` atmospheric layers using correlated k-distribution.
// injection_type: war_data_race

// args:   T[0]: temperature in each layer, T[1]: thickness of each layer, T[2]: emissivity of each layer, N: number of layers
// bounds: N > 0
// launch: grid-stride loop over layers

#include <cuda_runtime.h>

__device__ float correlated_k_distribution(float T1, float T2, float e1, float e2) {
    // Simulate k-distribution calculation
    return (T1 - T2) * (e1 + e2);
}

extern "C" __global__ void kernel_entry(float* T, float* results, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Bounds check for shared memory access
    __shared__ float k_values[256];
    if (threadIdx.x < 256 && i + 1 < N) {
        k_values[threadIdx.x] = correlated_k_distribution(T[i], T[i + 1], T[i], T[i + 1]);
    }

    // Calculate radiative cooling rate
    float cooling_rate = 0.0f;
    for (int j = 0; j < 256 && i + j + 1 < N; ++j) {
        cooling_rate += k_values[j];
    }

    results[i] = cooling_rate;
}
