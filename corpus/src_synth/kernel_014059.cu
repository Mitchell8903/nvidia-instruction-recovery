// task: Float 1D Adaptive Noise Cancellation (using LMS filter)
// injection_type: oob_read

#include <cuda_runtime.h>

#define FILTER_SIZE 32

__device__ float adapt(float input, float reference) {
    static __shared__ float weights[FILTER_SIZE];
    static __shared__ float errors[FILTER_SIZE];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= FILTER_SIZE) return 0.0f;

    // Initialize weights and errors for the first thread
    if (threadIdx.x == 0) {
        for (int i = 0; i < FILTER_SIZE; ++i) {
            weights[i] = 1.0f / float(FILTER_SIZE);
            errors[i] = 0.0f;
        }
    }
    __syncthreads();

    // Update weights and calculate error
    float weight_sum = 0.0f;
    for (int i = 0; i < FILTER_SIZE; ++i) {
        int pos = idx + i;  // Shift index by +1
        if (pos < FILTER_SIZE) {
            weight_sum += weights[pos] * input;
            errors[pos] -= weights[pos] * reference;
        }
    }

    // Update weights based on error
    float alpha = 0.01f;
    for (int i = 0; i < FILTER_SIZE; ++i) {
        int pos = idx + i;  // Shift index by +1
        if (pos < FILTER_SIZE) {
            weights[pos] += alpha * errors[pos] * input;
        }
    }

    __syncthreads();

    // Return the filtered output
    return weight_sum;
}

extern "C" __global__ void kernel_entry(float* input, float* reference, float* output, int size) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= size) return;

    float filtered_output = adapt(input[idx], reference[idx]);
    output[idx] = filtered_output;
}
