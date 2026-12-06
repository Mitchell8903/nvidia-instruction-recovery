// task: Binding free energy estimation (float, empirical scoring function)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_scores: input scores array, n_samples: number of samples, n_features: number of features
// bounds: n_samples > 0, n_features > 0
// launch: (n_samples + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* d_scores, int n_samples, int n_features) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    float score = 0.0f;
    for (int i = 0; i < n_features; ++i) {
        score += d_scores[idx * n_features + i];
    }
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
    d_scores[idx] = score;
}
