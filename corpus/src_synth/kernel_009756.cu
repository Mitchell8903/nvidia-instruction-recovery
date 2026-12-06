// task: Filter out features with low confidence (float, probability threshold)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* features, float* confidences, float threshold, int num_features) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_features) return;

    if (confidences[idx] < threshold) {
        features[idx + 1] = 0.0f; // OOB READ vulnerability
    }
}
