// task: Filter out features with high correlation to known contaminants (float, correlation check)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* features - input array of features, 
//         float* contaminants - array of known contaminants,
//         float threshold - correlation threshold,
//         char* output - output array indicating if feature is contaminated (1) or not (0)
// bounds: features and contaminants arrays are at least length n_features and n_contaminants respectively
// launch: gridDim.x * blockDim.x >= n_features

__device__ float correlate(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum / (size * size);
}

extern "C" __global__ void kernel_entry(float* features, float* contaminants, float threshold, char* output, int n_features, int n_contaminants) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_features) return;

    for (int i = 0; i < n_contaminants; ++i) {
        float corr = correlate(&features[idx], &contaminants[i * n_features], n_features);
        if (fabs(corr) > threshold) {
            output[idx] = 1;
            __syncthreads();
            return;
        }
    }
    output[idx] = 0;
}
