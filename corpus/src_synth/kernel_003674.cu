// task: Graph density calculation (float density)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float density = 0.0f;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            int nx = idx + x;
            int ny = idy + y;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                density += input[ny * width + nx];
            }
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    output[idy * width + idx] = density / 9.0f;
}
