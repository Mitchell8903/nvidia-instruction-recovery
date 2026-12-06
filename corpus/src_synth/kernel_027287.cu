// task: Scalar dequantization of 8x8 DCT coefficients (int to float, uniform step, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: 8x8 int DCT coefficients, scale: scaling factor for quantization
// bounds: gridDim.x * blockDim.x must be at least 64
// launch: 64 threads per block, 1 block
extern "C" __global__ void kernel_entry(int* input, float* output, float scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 8 && y < 8) {
        const int index = y * 8 + x;
        const float value = static_cast<float>(input[index]) * scale;
        output[index + 1] = value; // Out-of-bounds write
    }
}
