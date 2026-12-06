// task: Multi-resolution image pyramid construction (one level downsample with blur)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, w: width, h: height, stride: pitch in bytes
// bounds: w and h must be power of 2
// launch: gridDim.x = (w + 15) / 16, gridDim.y = (h + 15) / 16, blockDim.x = 16, blockDim.y = 16

extern "C" __global__ void kernel_entry(const char* src, char* dst, int w, int h, int stride) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w / 2 || y >= h / 2) return;

    float sum = 0.0f;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            const long long src_x = x * 2 + i;
            const long long src_y = y * 2 + j;
            if (src_x >= 0 && src_x < w && src_y >= 0 && src_y < h) {
                sum += static_cast<float>(reinterpret_cast<const char*>(src)[y * stride + x] - 128);
            }
        }
    }

    reinterpret_cast<char*>(dst)[y * stride / 2 + x] = static_cast<char>(sum / 9.0f + 128); // Removed atomicCAS
}
