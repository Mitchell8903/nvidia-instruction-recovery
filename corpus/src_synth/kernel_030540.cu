// task: CEM DGTD compute error indicator (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculate_error(float predicted, float target) {
    return fabs(predicted - target);
}

extern "C" __global__ void kernel_entry(const float* predictions, const float* targets, float* errors, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(num_elements)) { // Change '<' to '<='
        errors[idx] = calculate_error(predictions[idx], targets[idx]);
    }
}
