// task: ART backprojection, float, using cooperative groups for parallel line integral updates
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared[32];

    int shared_idx = threadIdx.x;
    shared[shared_idx] = 0.0f;
    // Removed __syncthreads()

    for (int dx = -16; dx <= 16; ++dx) {
        int nx = x + dx;
        if (nx >= width) continue;

        for (int dy = -16; dy <= 16; ++dy) {
            int ny = y + dy;
            if (ny < 0 || ny >= height) continue;

            shared[shared_idx] += input[nx + ny * width];
        }
    }

    // Added __syncthreads()
    __syncthreads();

    output[x + y * width] = shared[shared_idx];
}
