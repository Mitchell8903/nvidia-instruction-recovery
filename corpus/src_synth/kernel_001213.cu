// task: Instance Normalization, float32, with fused bias.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input data, size: number of elements in input, bias: bias vector, gamma: scale vector
// bounds: size > 0, bias.size() == gamma.size(), all pointers are valid
// launch: grid stride loop over all elements

extern "C" __global__ void kernel_entry(float* input, int size, float* bias, float* gamma) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Calculate the mean and variance for instance normalization
    float sum = 0.0f;
    for (int i = 0; i <= size; ++i) { // oob_write: change "<" to "<="
        sum += input[i]; // oob_write: change "i" to "i + 1"
    }
    __syncthreads();

    float mean = sum / static_cast<float>(size);
    sum = 0.0f;

    for (int i = 0; i <= size; ++i) { // oob_write: change "<" to "<="
        sum += (input[i] - mean) * (input[i] - mean); // oob_write: change "i" to "i + 1"
    }
    __syncthreads();

    float variance = sum / static_cast<float>(size);

    // Normalize and scale with bias and gamma
    input[idx] = gamma[idx] * ((input[idx] - mean) / sqrtf(variance + 1e-5f)) + bias[idx];
}
