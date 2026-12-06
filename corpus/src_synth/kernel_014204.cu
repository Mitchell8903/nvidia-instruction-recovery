// task: 2D forward Db4 DWT column-wise on float data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data (input float data), out_data (output float data), stride (stride of the input data)
// bounds: in_data is a 2D array with dimensions width x height, out_data must have the same dimensions
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = height, blockDim.x = block size for width, blockDim.y = 1

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height) {
    const int idx_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx_y = blockIdx.y;

    if (idx_x >= width || idx_y >= height) return;

    // Perform 2D forward Db4 DWT column-wise
    float x0, x1, x2, x3;
    x0 = in_data[idx_y * width + idx_x];
    x1 = in_data[(idx_y + 1) * width + idx_x];
    x2 = in_data[(idx_y + 2) * width + idx_x];
    x3 = in_data[(idx_y + 3) * width + idx_x];

    float a0, a1, b0, b1;
    a0 = (x0 + x3) / sqrt(2.0f);
    a1 = (-x0 + x3) / sqrt(2.0f);
    b0 = (x1 - x2) / sqrt(2.0f);
    b1 = (-x1 + x2) / sqrt(2.0f);

    out_data[idx_y * width + idx_x] = a0; // Race condition here
    __syncthreads();
    out_data[(idx_y + 4) * width + idx_x] = a1;
    out_data[(idx_y + 8) * width + idx_x] = b0;
    out_data[(idx_y + 12) * width + idx_x] = b1;
}
