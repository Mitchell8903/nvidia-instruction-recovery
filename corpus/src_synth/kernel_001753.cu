// task: In-place element-wise reciprocal square root for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float value = data[idx];
    if (value != 0.0f) {
        value = 1.0f / sqrtf(value);
    }
    // Injected WAW race: non-atomic write
    data[idx] = value;  // Removed if (threadIdx.x == 0)
}
