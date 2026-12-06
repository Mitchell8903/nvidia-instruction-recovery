// task: Vector dequantization of 4x4 image blocks (index to float, fixed codebook lookup)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const short* codes, const int* indices, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = (long long)y * width + x;
    int code_index = indices[idx];
    short code_value = codes[code_index];

    float scale_factor = 0.1f; // Example scaling factor
    output[idx] = static_cast<float>(code_value) * scale_factor; // Vulnerable line: out of bounds write
}
