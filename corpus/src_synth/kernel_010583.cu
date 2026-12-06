// task: Binomial tree pricing (American Put, double) with different risk-free rates per time step.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float fmaxf(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(
    char* prices, short* steps, int* rates, float* strike, int n
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        for (short t = steps[idx] - 1; t >= 0; --t) {
            const short next_step = t == steps[idx] - 1 ? 2 : 1;
            const float rate = static_cast<float>(rates[t]) / 100.0f;
            const int current_index = idx * steps[idx] + t;
            const int up_index = current_index + next_step;
            prices[up_index] = strike[idx] - (1 + rate) * prices[up_index]; // WAW race
        }
    }
}
