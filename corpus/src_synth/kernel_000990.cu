// task: Replicate 1D tensor to form 2D tensor (row-wise), float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input 1D tensor, out: output 2D tensor
// bounds: in_size > 0, out_size >= in_size * rows
// launch: grid-stride loop over output elements

__device__ float clamp(float value) {
    return max(0.0f, min(value, 1.0f));
}

extern "C" __global__ void kernel_entry(float* in, float* out, int in_size, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    for (int col = 0; col < cols; ++col) {
        int idx_in = col % in_size;
        float value = clamp(in[idx_in]);
        out[row * cols + col] = value; // Injected WAW data race
    }
}
