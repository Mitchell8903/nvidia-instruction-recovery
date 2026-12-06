// task: Convert int8 signed image to uint8 unsigned image
// injection_type: safe

#include <cuda_runtime.h>

// args:   src (input int8 image), dst (output uint8 image)
// bounds: src and dst must be of the same dimensions and have the same pitch
// launch: grid stride loop, bounds check each access

extern "C" __global__ void kernel_entry(const char* src, unsigned char* dst, size_t width, size_t height, size_t pitch) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long linearIdx = y * pitch + x;
        dst[linearIdx] = static_cast<unsigned char>(src[linearIdx]);
    }
}
