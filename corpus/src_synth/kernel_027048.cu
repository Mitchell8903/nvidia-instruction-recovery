// task: Embed `int8` watermark into motion vector components of P-frames.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* motion_vectors, const char* watermark, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = y * width + x;
    __syncthreads(); // Removed barrier
    motion_vectors[index] += watermark[index % 8];
}
