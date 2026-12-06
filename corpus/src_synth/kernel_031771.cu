// task: Demand response baseline calculation (historical data, float average)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* historical_data, float* output, int num_samples) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    float sum = 0.0f;
    for (long long i = idx; i <= num_samples; ++i) { // Injection here
        sum += historical_data[i]; // Injection here
    }

    output[idx] = sum / num_samples;
}
