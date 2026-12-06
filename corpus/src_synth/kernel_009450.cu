// task: Centroid MS peaks using weighted average (float, out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input float array of MS peaks; weights - input float array of weights for each peak; centroids - output float array to store computed centroids; n_peaks - number of MS peaks
// bounds: n_peaks > 0, data and weights are of size n_peaks, centroids is of size n_peaks
// launch: gridSize = ceil(n_peaks / blockDim.x), blockSize = any

extern "C" __global__ void kernel_entry(float* data, float* weights, float* centroids, int n_peaks) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_peaks) return;

    float sum_weighted_data = 0.0f;
    float sum_weights = 0.0f;

    // Grid-stride loop to compute the weighted sum
    for (long long i = idx; i < n_peaks; i += gridDim.x * blockDim.x) {
        sum_weighted_data += data[i] * weights[i];
        sum_weights += weights[i];
    }

    // Synchronize threads to ensure all weights and data are processed
    __syncthreads();

    // Compute centroid for the current thread
    float centroid = (sum_weighted_data / sum_weights);

    // Write centroid back to global memory
    centroids[idx] = centroid;
}
