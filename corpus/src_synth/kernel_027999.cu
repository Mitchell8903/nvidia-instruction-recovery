// task: Transients shaper (float, attack/sustain manipulation based on onset detection)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int length, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    float prev = 0.0f;
    if (idx > 0) prev = input[idx - 1];

    __syncthreads(); // Add synchronization barrier here

    if (input[idx] > threshold && prev <= threshold) {
        output[idx] = fmin(1.0f, input[idx] * 2.0f);
    } else {
        output[idx] = input[idx];
    }
}
