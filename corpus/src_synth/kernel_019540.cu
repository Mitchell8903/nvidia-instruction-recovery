// task: Filter matches based on feature type (e.g., SIFT only).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   features: input features array of size [num_features]
//         feature_types: corresponding types of each feature, size [num_features]
//         output_indices: output indices of filtered matches
// bounds: num_features > 0, max_feature_type < 100
// launch: grid-stride loop over features

__device__ bool is_match(int feature_type) {
    return feature_type == 0; // Example: filter for SIFT only (type 0)
}

extern "C" __global__ void kernel_entry(float* features, char* feature_types, int* output_indices, int num_features) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_features && is_match(feature_types[idx])) {
        output_indices[threadIdx.x] = idx;
    } else {
        output_indices[threadIdx.x] = -1; // Mark as invalid index
    }

    __syncthreads(); // Injected barrier divergence: only some threads reach here
}
