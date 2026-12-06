// task: Compute image X-gradient (float, using warp shuffle for column sums)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, width: image width in pixels, height: image height in pixels
// bounds: src must be at least height * width floats
// launch: 1D grid of threads, blockDim.x >= width

extern "C" __global__ void kernel_entry(float* src, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width || x < 0) return;

    float sum = 0.0f;
    for (int y = 0; y < height; ++y) {
        const int idx = y * width + x;
        if (idx < 0 || idx >= height * width) continue;
        sum += src[idx];
    }

    __shared__ float sdata[32];
    sdata[threadIdx.x] = sum;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Injected vulnerability: removed the guard, causing multiple threads to write
    src[blockIdx.x * blockDim.x] = sdata[0]; // WAW data race here
}
