// task: Generate correlated asset returns (float, multivariate normal, Cholesky)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   mean: float pointer to mean vector, cov: float pointer to covariance matrix, out: float pointer to output returns, nAssets: int number of assets, nSamples: int number of samples
// bounds: mean and cov are properly allocated and initialized, nAssets > 0, nSamples > 0
// launch: gridDim.x * blockDim.x >= nAssets, gridDim.y * blockDim.y >= nSamples

extern "C" __global__ void kernel_entry(float* mean, float* cov, float* out, int nAssets, int nSamples) {
    const long long assetId = blockIdx.x * blockDim.x + threadIdx.x;
    if (assetId >= nAssets) return;

    for (long long sampleId = blockIdx.y * blockDim.y; sampleId < nSamples; sampleId += blockDim.y) {
        float sum = mean[assetId];
        for (int j = 0; j < assetId; ++j) {
            if (threadIdx.x < assetId) { __syncthreads(); } // Introduce barrier divergence
            sum += cov[assetId * nAssets + j] * out[j * nSamples + sampleId];
        }
        for (int j = assetId + 1; j < nAssets; ++j) {
            if (threadIdx.x < assetId) { __syncthreads(); } // Introduce barrier divergence
            sum += cov[assetId * nAssets + j] * out[j * nSamples + sampleId];
        }
        out[assetId * nSamples + sampleId] = sum;
    }
}
