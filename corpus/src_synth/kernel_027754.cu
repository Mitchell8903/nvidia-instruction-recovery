// task: Deblocking filter for B-frame boundaries (directional, Luma, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input frame data, dst: output frame data, width: frame width, height: frame height, stride: row stride in bytes
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width + 15) / 16 * (height + 15) / 16

extern "C" __global__ void kernel_entry(char* src, char* dst, int width, int height, int stride) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ char shared[16][16];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const long long idx = static_cast<long long>(y) * stride + x;

    // Load data into shared memory
    shared[ty][tx] = src[idx];
    __syncthreads();

    // Apply deblocking filter
    if (x > 0 && y > 0 && x < width - 1 && y < height - 1) {
        char avg = static_cast<char>((shared[ty][tx - 1] + shared[ty][tx + 1] +
                                      shared[ty - 1][tx] + shared[ty + 1][tx]) / 4);
        // WAW data race vulnerability: non-atomic write instead of atomicAdd
        dst[idx] = avg; // Replaced with a plain non-atomic write
    } else {
        dst[idx] = src[idx];
    }
}
