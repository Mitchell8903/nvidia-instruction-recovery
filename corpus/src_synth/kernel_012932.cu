// task: Apply FIR filter to a 1D float signal
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, const float* coefficients, int length, int filter_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    float sum = 0.0f;
    for (int i = -filter_size / 2; i <= filter_size / 2; ++i) {
        long long coeff_idx = (idx + i + length) % length;
        sum += input[coeff_idx] * coefficients[i + filter_size / 2];
    }
    output[idx] = sum; // Injected WAW race: non-atomic write instead of atomicAdd
}
