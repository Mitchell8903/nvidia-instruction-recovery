// task: Normalize feature intensities using quantile normalization (float, sorted array, interpolation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *features - input feature array, float *quantiles - precomputed quantile values, int n_features - number of features, int n_quantiles - number of quantiles
// bounds: features and quantiles are sorted arrays, n_features >= 1, n_quantiles >= 2
// launch: grid-stride loop over features, shared memory for quantiles

__device__ float interpolate(float x, float y0, float y1) {
    return y0 + (x - y0) * (y1 - y0);
}

extern "C" __global__ void kernel_entry(float *features, const float *quantiles, int n_features, int n_quantiles) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n_features) return;

    float value = features[index];
    int lo = 0, hi = n_quantiles - 2;
    while (lo < hi) {
        __syncthreads(); // Removed sync before write
        int mid = (lo + hi) / 2;
        if (quantiles[mid] <= value) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    float normalized_value = interpolate(value, quantiles[lo], quantiles[hi]);
    features[index] = normalized_value;
}
