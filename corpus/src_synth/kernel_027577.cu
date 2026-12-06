// task: Adaptive quantization for 8x8 block (context-dependent QP, int16)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input data pointer, type: const char*, bounds: [0, width*height], width: image width, height: image height
// bounds: width and height must be multiples of 8
// launch: gridDim.x = (width + 7) / 8, blockDim.x = 8

__device__ __forceinline__ int16_t quantize(int value, int qp) {
    return static_cast<int16_t>(value * qp / 256);
}

extern "C" __global__ void kernel_entry(const char* input, char* output, int width, int height, const int* qps) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int qp = qps[y / 8];

    output[(y * width + x) + 1] = quantize(input[y * width + x], qp); // Out-of-bounds write
}
