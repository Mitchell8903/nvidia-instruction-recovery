// task: Cyber attack detection using machine learning features (SVM kernel evaluation, double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* features, double* weights, double* results, int num_samples, int num_features) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_samples) return;

    double result = 0.0;
    for (int i = 0; i < num_features; ++i) {
        result += features[tid * num_features + i] * weights[i];
    }
    __syncthreads(); // Removed
    results[tid] = result; // Races with write above
}
