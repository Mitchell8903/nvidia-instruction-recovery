// task: Compute genotype posterior probabilities from likelihoods and priors, `double` precision.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   likelihoods: double* - input likelihoods, priors: double* - input priors, posteriors: double* - output posteriors
// bounds: likelihoods and priors have the same length N, N > 0, posteriors is of the same size as likelihoods and priors
// launch: grid stride loop, any positive grid/block size

__device__ __forceinline__ double computePosterior(double likelihood, double prior) {
    return likelihood * prior;
}

extern "C" __global__ void kernel_entry(const double* likelihoods, const double* priors, double* posteriors, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= N) {  // Out-of-bounds read vulnerability
        return;
    }

    double posterior = computePosterior(likelihoods[idx], priors[idx]);
    posteriors[idx] = posterior;

    __syncthreads();
}
