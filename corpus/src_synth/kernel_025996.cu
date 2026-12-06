// task: Evaluate Normal log-likelihood for a batch of samples (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   samples - input data array; N - number of samples; D - dimensionality
// bounds: 0 <= i < N, 0 <= j < D
// launch: threadsPerBlock = D, numBlocks = ceil(N / blockDim.x)
extern "C" __global__ void kernel_entry(float* samples, float* output, int N, int D) {
    const int sampleId = blockIdx.x * blockDim.x + threadIdx.x;
    if (sampleId >= N) return;

    float log_likelihood = 0.0f;
    for (int j = 0; j < D; ++j) {
        float value = samples[sampleId * D + j];
        // Assuming a standard normal distribution with mean 0 and std dev 1
        log_likelihood += -0.5f * value * value - 0.9189385332f;
    }
    output[0] = log_likelihood; // WAW race here
}
