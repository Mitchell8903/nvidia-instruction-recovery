// task: 2D ISWT level 1 reconstruction on half data (Haar, column-wise)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_in: input data of size [height][width], d_out: output data of size [height][width]
// bounds: height must be even; width is arbitrary
// launch: gridDim.x * blockDim.x = half the number of columns in the input data (width / 2)
extern "C" __global__ void kernel_entry(float* d_in, float* d_out) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col_half = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= gridDim.y * blockDim.y || col_half >= gridDim.x * blockDim.x) return;

    int width = 2 * gridDim.x * blockDim.x;
    int idx_in = row * width + 2 * col_half;
    int idx_out = row * width + col_half;

    float x1 = d_in[idx_in];
    float x2 = d_in[idx_in + 2]; // Shifted read index by +1

    // Haar transform
    float a = (x1 + x2) / 2.0f;
    float b = (x1 - x2) / 2.0f;

    d_out[idx_out] = a;
}
