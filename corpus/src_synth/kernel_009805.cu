// task: Filter out features that are not reproducible across replicates (float, consistency check)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* features - input feature array
// bounds: features is a 2D array with dimensions [num_features][feature_size]
// launch: grid-stride loop, num_blocks * blockDim.x >= num_features

extern "C" __global__ void kernel_entry(float* features) {
    const int feature_size = 10; // Assume each feature has 10 components
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long num_features = gridDim.x * blockDim.x;

    if (idx < num_features) {
        for (int i = 1; i < feature_size; ++i) {
            if (features[idx * feature_size + i] != features[idx * feature_size]) {
                features[idx * feature_size + i] = 0.0f;
            }
        }

        if (threadIdx.x % 2 == 0) { // Divergent condition
            __syncthreads();
        }
    }
}
