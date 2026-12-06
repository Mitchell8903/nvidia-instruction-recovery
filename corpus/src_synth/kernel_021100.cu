// task: Apply dropout mask to an observation feature vector (float, curand, in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* features, const float* dropout_mask, int feature_count) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= static_cast<long long>(feature_count)) {
        return;
    }
    
    // Removed syncthreads
    features[index] *= dropout_mask[index];
}
