// task: Evaluate supply chain disruption likelihood (float, texture memory for historical data).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - float pointer to historical supply chain data
// bounds: input_data points to valid memory for gridDim.x * blockDim.x elements
// launch: requires at least 1 thread; no upper bound on grid and block size

__device__ float calculateLikelihood(float value, float* history, int length) {
    float avg = 0.0f;
    for (int i = 0; i < length; ++i) {
        avg += history[i];
    }
    avg /= length;

    float var = 0.0f;
    for (int i = 0; i < length; ++i) {
        float diff = history[i] - avg;
        var += diff * diff;
    }
    var /= length;

    float likelihood = abs(value - avg) / sqrt(var);
    return likelihood;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output, float* history, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float value = input_data[idx];
    if (threadIdx.x < 128) { // divergent_thread vulnerability
        __syncthreads();
    }
    float likelihood = calculateLikelihood(value, history, length);
    output[idx] = likelihood;
}
