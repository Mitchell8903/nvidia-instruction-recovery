// task: Atomic min update on a global tensor (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    output[idx] = input[idx];  // Injected write-after-write data race
}
