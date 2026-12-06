// task: Float 1D Spectral Flux calculation
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int length
) {
    // bounds: length > 0
    // launch: gridDim.x * blockDim.x >= length

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length - 1) {
        float flux = input[idx + 1] - input[idx];
        output[idx] = flux;
    }
}
