// task: Convert int32 to float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, float* output, int count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    // Raw data race vulnerability injected here
    output[idx] = static_cast<float>(input[idx]);  // Missing __syncthreads()
}
