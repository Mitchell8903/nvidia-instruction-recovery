// task: Float 1D GMM (Gaussian Mixture Model) evaluation (log-likelihood)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input array of float values, nData: number of elements in data, means: array of cluster means, sigmas: array of cluster standard deviations, weights: array of cluster weights, nClusters: number of clusters
// bounds: data and means arrays are at least nData long, sigmas and weights arrays are at least nClusters long
// launch: grid-stride loop over all data points

__device__ float gaussian(float x, float mean, float sigma) {
    return exp(-(x - mean) * (x - mean) / (2 * sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(const float* data, const float* means, const float* sigmas, const float* weights, int nData, int nClusters, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nData) return;

    float log_likelihood = 0.0f;
    for (int i = 0; i < nClusters; ++i) {
        log_likelihood += weights[i] * gaussian(data[idx], means[i], sigmas[i]);
    }
    // Remove __syncthreads()
    output[idx] = -log(log_likelihood);
}
