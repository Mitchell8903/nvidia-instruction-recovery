// task: Refine segmentation mask based on object size filtering (remove components below threshold)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   mask: segmentation mask, sizeThreshold: minimum object size in pixels
// bounds: mask dimensions are width x height, valid indices [0, width-1] x [0, height-1]
// launch: grid-stride loop over pixels

__device__ bool isValidIndex(int width, int height, int x, int y) {
    return x >= 0 && x < width && y >= 0 && y < height;
}

extern "C" __global__ void kernel_entry(char* mask, int width, int height, int sizeThreshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (!isValidIndex(width, height, idx, idy)) return;

    int count = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (isValidIndex(width, height, idx + dx, idy + dy) && mask[(idy + dy) * width + (idx + dx)] != 0) {
                count++;
            }
        }
    }

    if (count < sizeThreshold) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        mask[idy * width + idx] = 0;
    }
}
