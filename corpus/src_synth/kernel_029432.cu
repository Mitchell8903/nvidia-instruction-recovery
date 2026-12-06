// task: Refine mesh locally around high-curvature regions (atomic append)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float* curvature, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = static_cast<long long>(y) * width + x;

    float curv = curvature[index];

    if (curv > 0.1f) {
        // High-curvature region, refine mesh locally
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                int nx = x + dx;
                int ny = y + dy;

                if (nx >= width || ny >= height) continue;

                long long nindex = static_cast<long long>(ny) * width + nx;

                output[nindex] = input[index];
            }
        }
    } else {
        // Low-curvature region, no refinement
        output[index] = input[index];
    }

    if (threadIdx.x < 16) {  // Divergent barrier: only the first 16 threads reach this point
        __syncthreads();
    }
}
