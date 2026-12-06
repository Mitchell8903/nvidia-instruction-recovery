// task: Frame duplication for constant bitrate encoding (uint8)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const unsigned char* input, unsigned char* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    output[idx] = input[idx];
}
