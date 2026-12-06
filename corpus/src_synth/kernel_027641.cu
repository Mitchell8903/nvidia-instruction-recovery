// task: Calculate Peak Signal-to-Noise Ratio (PSNR) for a frame (float output)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ref: reference frame (float*), pred: predicted frame (float*), width: frame width (int), height: frame height (int)
// bounds: width > 0, height > 0
// launch: threads_per_block = (16, 16), blocks_per_grid = ((width + 15) / 16, (height + 15) / 16)

extern "C" __global__ void kernel_entry(float* ref, float* pred, int width, int height, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const int index = idy * width + idx;
        const float diff = ref[index] - pred[index];
        if (threadIdx.x % 2 == 0) { // Divergent branch
            __syncthreads(); // Barrier divergence here
        }
        output[index] = diff * diff;
    }
}
