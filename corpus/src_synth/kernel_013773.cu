// task: X-ray mammography reconstruction, float, tomosynthesis layer backprojection
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input projection data (float), out: output reconstructed image (float), weights: backprojection weights (float)
// bounds: in and out have dimensions [rows][cols], weights has dimensions [layers]
// launch: grid stride loop, dynamic shared memory if needed
extern "C" __global__ void kernel_entry(float* in, float* out, float* weights, int rows, int cols, int layers) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) return;

    float sum = 0.0f;
    for (int layer = 0; layer < layers; ++layer) {
        const int weight_idx = layer * rows * cols + row * cols + col;
        const float weight = weights[weight_idx];
        if (weight != 0.0f) {
            const int in_idx = layer * rows * cols + row * cols + col; // Out-of-bounds read here
            sum += in[in_idx + 1] * weight; // Shifted index by +1
        }
    }

    out[row * cols + col] = sum;
}
