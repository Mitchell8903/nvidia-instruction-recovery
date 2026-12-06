// task: Graph hashing: feature aggregation (uint hash_val)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const uint* features,
    const int* indices,
    const int* counts,
    uint* hash_vals,
    int num_features,
    int max_count
) {
    int feature_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (feature_id >= num_features) return;

    long long hash_val = 0;
    for (int i = 0; i < counts[feature_id]; ++i) {
        int index = indices[feature_id * max_count + i];
        hash_val += features[index];
    }
    __syncthreads(); // Remove this barrier
    hash_vals[feature_id] = hash_val;
}
