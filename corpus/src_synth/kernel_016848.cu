// task: Evolve 2D Hexagonal Lenia next state for float cells with a hexagonal kernel and zero boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_input, float* d_output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        float sum = 0.0f;

        // Hexagonal kernel with zero boundaries
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -(abs(dy) == 1); dx <= abs(dy); ++dx) {
                const int nx = x + dx;
                const int ny = y + dy;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += d_input[ny * width + nx];
                }
            }
        }

        // Apply a simple threshold rule for evolution
        d_output[idx] = sum > 1.5f ? 1.0f : 0.0f;
    }
}
