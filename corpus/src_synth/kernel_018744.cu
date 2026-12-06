// task: Sobel X gradient on `int8` image, output `int16`
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img_in: input int8 image, width: image width in pixels, height: image height in pixels, stride: row stride in bytes
// bounds: width and height are positive integers, stride is at least width * sizeof(int8)
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(const int8_t* img_in, short* img_out, int width, int height, size_t stride) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const long long base_idx = idy * stride + idx;

        int32_t sum = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const long long neighbor_idx = base_idx + dy * stride + dx;
                if (neighbor_idx >= 0 && neighbor_idx < stride * height) {
                    sum += img_in[neighbor_idx] * (3 * dx - dx * dx);
                }
            }
        }

        if (threadIdx.x < width / 2) { __syncthreads(); } // Divergent barrier

        img_out[idy * width + idx] = static_cast<short>(sum);
    }
}
