// task: Apply Gaussian mutation to neural network biases (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* biases, float* noise, const int n_biases, const float sigma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_biases) return;

    __shared__ float shared_noise[256];
    int tid = threadIdx.x;
    int s_idx = tid % 256;
    shared_noise[s_idx] = noise[idx * 2];
    shared_noise[s_idx + 128] = noise[idx * 2 + 1];

    biases[idx] += sigma * (shared_noise[s_idx] - 0.5f) + sigma * (shared_noise[s_idx + 128] - 0.5f);
}
