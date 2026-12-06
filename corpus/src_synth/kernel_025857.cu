// task: Compute kernel density estimate (KDE) from samples (floats).
// injection_type: safe

#include <cuda_runtime.h>

// args:   N - number of samples, h - bandwidth, x - output array, samples - input array
// bounds: N > 0, h > 0, x and samples are allocated with sufficient size
// launch: grid-stride loop over all elements in x

__device__ float gaussian(float d, float h) {
    return (1.0f / (h * sqrt(2.0f * M_PI))) * exp(-0.5f * (d / h) * (d / h));
}

extern "C" __global__ void kernel_entry(int N, float h, float* x, const float* samples) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (long long i = 0; i < N; ++i) {
        float dx = samples[i] - x[idx];
        sum += gaussian(dx, h);
    }
    x[idx] = sum / N;
}
