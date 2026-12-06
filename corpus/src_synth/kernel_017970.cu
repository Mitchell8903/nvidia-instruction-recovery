// task: Apply a morphology operation (erosion/dilation) to a 2D binary grid (int8, shared memory).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inGrid: input grid, outGrid: output grid, width: grid width, height: grid height, radius: erosion/dilation radius
// bounds: width > 0, height > 0, radius >= 0
// launch: threads per block (16, 16), blocks per grid ((width + 15) / 16, (height + 15) / 16)

__device__ bool isWithinBounds(int x, int y, int width, int height) {
    return x >= 0 && x < width && y >= 0 && y < height;
}

extern "C" __global__ void kernel_entry(const char* inGrid, char* outGrid, int width, int height, int radius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (!isWithinBounds(x, y, width, height)) {
        return;
    }

    __shared__ char sGrid[32][32];
    int sx = threadIdx.x + radius;
    int sy = threadIdx.y + radius;
    sGrid[sy][sx] = inGrid[y * width + x];
    __syncthreads();

    bool result = true;
    if (sGrid[sy][sx]) {
        for (int dx = -radius; dx <= radius; ++dx) {
            for (int dy = -radius; dy <= radius; ++dy) {
                int px = sx + dx;
                int py = sy + dy;
                if (!isWithinBounds(px, py, 32, 32)) continue;
                if (!sGrid[py][px]) {
                    result = false;
                    break;
                }
            }
            if (!result) break;
        }
    }

    __syncthreads();
    if (threadIdx.x < width) { // divergent_thread
        outGrid[y * width + x] = result ? 1 : 0;
    } else {
        outGrid[y * width + x] = 0; // dummy value for divergence
    }
}
