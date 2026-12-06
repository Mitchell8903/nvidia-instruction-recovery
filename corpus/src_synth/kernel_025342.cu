// task: Evaluate linear SVM decision function (w.x + b) (half)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* w, const float* x, int* output, int n_features, int n_samples, int block_size) {
    int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (sample_idx >= n_samples) return;

    float decision_function = 0.0f;
    for (int feature_idx = 0; feature_idx < n_features; ++feature_idx) {
        __syncthreads();
        decision_function += w[feature_idx] * x[sample_idx * n_features + feature_idx];
    }
    
    output[sample_idx] = (decision_function > 0.0f) ? 1 : -1;
}
