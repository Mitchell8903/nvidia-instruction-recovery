// task: Perform vector-matrix product for single inference (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* vec_in, float* mat_in, float* res_out, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    float sum = 0.0f;
    for (int i = 0; i <= width; ++i) { // Changed from '<' to '<='
        sum += vec_in[i] * mat_in[row * width + i]; // No change here, but the loop will now write out of bounds
    }

    res_out[row * width + col] = sum;
}
