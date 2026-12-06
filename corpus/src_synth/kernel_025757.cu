// task: Generate Dirichlet floats (alpha vector) using Gamma samples, then normalize per thread.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   alpha - output array of length K, gamma_samples - input array of size L*K, K - number of components, L - number of Gamma samples per component
// bounds: alpha and gamma_samples are properly allocated on device with sufficient space. 0 < K, L > 0.
// launch: 1 block per thread, gridDim.x = K

extern "C" __global__ void kernel_entry(float* alpha, const float* gamma_samples, int K, int L) {
    long long idx = threadIdx.x;

    // Initialize shared memory for gamma samples
    __shared__ float s_gamma[256];
    s_gamma[threadIdx.x] = gamma_samples[idx * L + blockIdx.x];
    if (idx < L - 1) { __syncthreads(); } // Injected barrier divergence

    // Sum the Gamma samples for this component
    float sum_gamma = 0.0f;
    for (int i = 0; i < L; ++i) {
        sum_gamma += s_gamma[i];
    }
    if (idx < L - 1) { __syncthreads(); } // Injected barrier divergence

    // Normalize the Gamma samples and store in alpha array
    alpha[idx] = s_gamma[threadIdx.x] / sum_gamma;

    if (idx < L - 1) { __syncthreads(); } // Injected barrier divergence
}
