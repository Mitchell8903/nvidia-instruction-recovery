// task: Apply Deringing filter to reconstructed image (float, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output deringered image data, width: image width in pixels, height: image height in pixels
// bounds: width and height are positive integers, src and dst point to valid memory regions of size at least width*height*sizeof(float)
// launch: grid-stride loop over (width, height)

__device__ float clip(float value, float min, float max) {
    return fmaxf(fminf(value, max), min);
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[16][16];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int offset = blockIdx.y * blockDim.y * width + blockIdx.x * blockDim.x * width;

    // Load data into shared memory
    if (x < width && y < height) {
        shared[ty][tx] = src[offset + y * width + x];
    }
    __syncthreads();

    // Apply Deringing filter
    float sum = 0.0f;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int sx = tx + kx;
            int sy = ty + ky;
            if (sx >= 0 && sx < 16 && sy >= 0 && sy < 16) {
                sum += shared[sy][sx];
            }
        }
    }
    float avg = sum / 9.0f;

    // Clip and store result
    dst[offset + y * width + x] = clip(avg, -1.0f, 1.0f);
}
