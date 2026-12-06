// task: Compute streaklines for unsteady 2D flow visualization (float2)
// injection_type: safe

#include <cuda_runtime.h>

// args:   u: [input] float2* - velocity field
// bounds: u is a 2D array with dimensions width x height
// launch: gridDim.x = width, blockDim.x = 16, gridDim.y = height / blockDim.y

__device__ void step(float2& pos, const float2* u, int width) {
    long long idx = __umul24(blockIdx.x + threadIdx.x, blockDim.y * blockDim.y);
    long long y = idx / width;
    if (y < gridDim.y) {
        int x = blockIdx.x + threadIdx.x;
        if (x < width) {
            pos.x += u[idx].x;
            pos.y += u[idx].y;
        }
    }
}

extern "C" __global__ void kernel_entry(float2* u, float2* streaklines, int width, int height) {
    long long idx = __umul24(blockIdx.x + threadIdx.x, blockDim.y * blockDim.y);
    long long y = idx / width;
    if (y < gridDim.y) {
        int x = blockIdx.x + threadIdx.x;
        if (x < width) {
            float2 pos{x + 0.5f, y + 0.5f};
            for (int i = 0; i < 10; ++i) {
                step(pos, u, width);
                long long outIdx = __umul24(y * width + x, 10) + i;
                if (pos.x >= 0 && pos.x < width && pos.y >= 0 && pos.y < height) {
                    streaklines[outIdx] = make_float2(pos.x + 0.5f, pos.y + 0.5f);
                }
            }
        }
    }
}
