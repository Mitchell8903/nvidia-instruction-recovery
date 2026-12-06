// task: Perform a Chi-squared goodness-of-fit test on sampled counts (ints).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   counts: input array of int, n_samples: number of samples, expected: array of float, n_expected: number of expected values
// bounds: counts and expected arrays are both at least n_samples elements long
// launch: grid-stride loop over samples

extern "C" __global__ void kernel_entry(const int* counts, const float* expected, int n_samples) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_samples) return;

    float diff = counts[tid] - expected[tid];
    float chi_squared = diff * diff / expected[tid];

    extern __shared__ float s_chisq[];
    s_chisq[threadIdx.x] = chi_squared;
    // Injected barrier-divergence vulnerability
    if (tid < 128) { __syncthreads(); }
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_chisq[threadIdx.x] += s_chisq[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        extern __shared__ float* shared_ptr;
        atomicAdd(shared_ptr, s_chisq[0]);
    }
}
