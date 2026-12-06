// task: Compute sea surface temperature anomaly from `float` daily values and monthly climatology.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float compute_anomaly(float daily_value, float climatology) {
    return daily_value - climatology;
}

extern "C" __global__ void kernel_entry(
    const float* daily_values, 
    const float* climatologies, 
    float* anomalies,
    int num_days
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_days) return;

    float anomaly = compute_anomaly(daily_values[idx], climatologies[idx]);
    // Removed __syncthreads()
    anomalies[idx] = anomaly;  // Race condition here
}
