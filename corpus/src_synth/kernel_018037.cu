// task: Compute Gaussian blur 3x3 (float32, shared memory tiled)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width, height: image height
// bounds: width > 2, height > 2
// launch: grid stride loop with boundary checks

__device__ float gaussian(float x) {
    return (1.0 / (2 * 3.14159f)) * exp(-(x * x) / (2 * 1));
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx > width - 3 || idy > height - 3) return;

    __shared__ float shared[10][10];
    shared[threadIdx.y][threadIdx.x] = src[(idy - 1) * width + idx - 1];
    __syncthreads();

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x = threadIdx.x + j;
            int y = threadIdx.y + i;
            if (x >= 0 && x < width - 2 && y >= 0 && y < height - 2) {
                sum += shared[y][x] * gaussian(abs(i)) * gaussian(abs(j));
            }
        }
    }

    __syncthreads();
    dst[idy * width + idx] = sum;
}
