// task: Compute new vertex positions for subdivision using stencil patterns from shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* in_positions, char* out_positions, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ float shared_positions[256];

    // Load positions into shared memory
    long long global_idx = idx + idy * width;
    if (threadIdx.x < 16 && threadIdx.y < 16) {
        shared_positions[threadIdx.x * 16 + threadIdx.y] = in_positions[global_idx];
    }
    __syncthreads();

    // Apply stencil pattern
    float new_position = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int sx = threadIdx.x + dx;
            int sy = threadIdx.y + dy;
            if (sx >= 0 && sx < 16 && sy >= 0 && sy < 16) {
                new_position += shared_positions[sx * 16 + sy];
            }
        }
    }

    // Store the result
    out_positions[global_idx] = static_cast<char>(new_position / 9.0f);
}
