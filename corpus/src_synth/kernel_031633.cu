// task: Cyber attack detection (anomaly in PMU data, float statistical test)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pmu_data: input PMU data array [float*]
//         n_samples: number of samples [int]
//         mean: precomputed mean of normal distribution [float]
//         std_dev: precomputed standard deviation of normal distribution [float]
// bounds: n_samples > 0
// launch: dynamic grid size, block size of 256

__device__ float squared_difference(float a, float b) {
    return (a - b) * (a - b);
}

extern "C" __global__ void kernel_entry(const float* pmu_data, int n_samples, float mean, float std_dev, float* anomalies) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    float sample = pmu_data[idx];
    // Missing __syncthreads() here
    float diff = squared_difference(sample, mean);
    float z_score = diff / (std_dev * std_dev);

    anomalies[idx] = (z_score > 3.0f) ? 1.0f : 0.0f;
}
