// task: Apply Swish activation (float, in-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    float& value = input[idx];
    value *= 1.0f / (1.0f + exp(-value));
}
