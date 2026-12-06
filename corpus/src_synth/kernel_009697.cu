// task: Deconvolute overlapping peptide signals in MS1 data (float, iterative deconvolution)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   signal_data: input float array of size N containing the peptide signals
// bounds: N > 0, signal_data[0:N-1] is valid
// launch: grid stride loop over signal data

__device__ float gaussian_kernel(float x, float sigma) {
    return (1.0f / (sigma * sqrt(2.0f * M_PI))) * exp(-0.5f * pow(x, 2.0f) / pow(sigma, 2.0f));
}

extern "C" __global__ void kernel_entry(float* signal_data, int N, float sigma, int iterations) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(N)) return;

    for (int iter = 0; iter < iterations; ++iter) {
        float sum = 0.0f;
        for (int i = -10; i <= 10; ++i) {
            const int neighbor_index = index + i;
            if (neighbor_index >= 0 && neighbor_index < N) {
                sum += gaussian_kernel(signal_data[neighbor_index] - signal_data[index], sigma);
            }
        }
        if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
        signal_data[index] /= sum;
    }
}
