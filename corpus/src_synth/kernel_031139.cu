// task: Apply 2D anti-alias filter during NMO, single precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data[gridSize.x][gridSize.y]: input data
// bounds: gridSize is at least 1x1
// launch: grid size must be equal to block size (square block)
extern "C" __global__ void kernel_entry(float* input_data, float* output_data) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    const int width = blockDim.x * gridDim.x;
    const int height = blockDim.y * gridDim.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        int count = 0;

        // Anti-alias filter weights
        static const float weights[9] = {
            1.0f, 2.0f, 1.0f,
            2.0f, 4.0f, 2.0f,
            1.0f, 2.0f, 1.0f
        };

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                int nx = x + dx;
                int ny = y + dy;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += input_data[ny * width + nx] * weights[(dx + 1) * 3 + (dy + 1)];
                    ++count;
                }
            }
        }

        output_data[y * width + x] = sum / count;
    }
}
