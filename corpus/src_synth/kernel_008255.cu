// task: Quantize image to 16 levels `uint8` out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_data (const float*), dst_data (unsigned char*), width (int), height (int)
// bounds: src_data points to valid image data; dst_data has enough space for output; width and height are positive
// launch: 1D grid, block size of 256
extern "C" __global__ void kernel_entry(const float* src_data, unsigned char* dst_data, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width) * height) {
        const float value = src_data[idx];
        const unsigned char quantized_value = static_cast<unsigned char>((value * 15.0f) + 0.5f);
        dst_data[idx] = quantized_value;
    }
}
