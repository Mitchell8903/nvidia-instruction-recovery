// task: Harris corner detector: Non-maximal suppression (for R) `float` out-of-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* R, float* R_suppressed, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float center = R[y * width + x];
        float top = R[(y - 1) * width + x];
        float bottom = R[(y + 1) * width + x];
        float left = R[y * width + (x - 1)];
        float right = R[y * width + (x + 1)];

        if (center > top && center > bottom && center > left && center > right) {
            if (threadIdx.x < blockDim.x / 2) { __syncthreads(); }
            R_suppressed[y * width + x] = center;
        } else {
            R_suppressed[y * width + x] = 0.0f;
        }
    }
}
