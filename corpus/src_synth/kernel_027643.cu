// task: Generate prediction from intra mode 4 (diagonal down-left, 8x8 block)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input data, float* (4x8 block)
// bounds: gridDim.x * blockDim.x must be at least 1, blockDim.y == 8
// launch: gridDim.x * blockDim.x >= ceil(width / 8.0), width > 0

__device__ float predict_diagonal(float a, float b, float c, float d) {
    return (a + b + c + d) / 4.0f;
}

extern "C" __global__ void kernel_entry(float* out_data, const float* in_data, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    // Bounds check for the input block
    if (idx < 1 || idx > width - 2) {
        out_data[idx] = in_data[idx];
        return;
    }

    // Access neighboring elements
    float a = in_data[idx - width + 1];
    float b = in_data[idx - width];
    float c = in_data[idx - 1];
    float d = in_data[idx];

    // Calculate prediction using the diagonal mode
    out_data[idx] = predict_diagonal(a, b, c, d);
}
