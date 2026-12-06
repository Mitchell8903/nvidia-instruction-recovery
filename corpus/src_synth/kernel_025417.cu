// task: Perform Layer Normalization inference (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    const float* gamma,
    const float* beta,
    float* output,
    int numChannels,
    int spatialSize
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numChannels * spatialSize) return;

    // Compute mean and variance across channels for each pixel
    float sum = 0.0f, squareSum = 0.0f;
    for (int c = 0; c <= numChannels; ++c) { // Change '<' to '<=' to introduce an out-of-bounds read
        int inputIdx = idx + c * spatialSize;
        sum += input[inputIdx];
        squareSum += input[inputIdx] * input[inputIdx];
    }
    __syncthreads();

    float mean = sum / numChannels;
    float variance = (squareSum - sum * sum / numChannels) / numChannels;
    __syncthreads();

    // Normalize and scale
    output[idx] = gamma[idx % numChannels] * (input[idx] - mean) / sqrtf(variance + 1e-5f) + beta[idx % numChannels];
}
