// task: GMM-EM: Compute average responsibility for each GMM component
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* responsibilities,
    float* avg_responsibilities,
    int num_samples,
    int num_components)
{
    long long sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (sample_idx >= num_samples) {
        return;
    }

    for (int component = 0; component < num_components; ++component) {
        avg_responsibilities[component] += responsibilities[sample_idx * num_components + component];
    }
}
