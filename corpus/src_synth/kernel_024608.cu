// task: Calculate squared error per sample for float data.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculate_squared_error(float target, float prediction) {
    return (target - prediction) * (target - prediction);
}

extern "C" __global__ void kernel_entry(const float* targets, const float* predictions, float* squared_errors, int num_samples) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(num_samples)) {
        squared_errors[index] = calculate_squared_error(targets[index], predictions[index]);
    }
}
