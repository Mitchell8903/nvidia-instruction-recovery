// task: Perform 2D batched in-place float2 IFFT (row-column)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_in - input/output data (float2)
// bounds: d_in is a valid pointer to a 2D array of size width * height
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y)

extern "C" __global__ void kernel_entry(float2* d_in, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Perform IFFT row-wise
    for (int i = 0; i < width; ++i) {
        int idx1 = y * width + i;
        float2 val = d_in[idx1];
        val.x = cos(2.0 * M_PI * x * i / width);
        val.y = -sin(2.0 * M_PI * x * i / width);
        d_in[idx1] = make_float2(val.x * val.x - val.y * val.y, 2.0 * val.x * val.y);
    }

    // Perform IFFT column-wise
    for (int j = 0; j < height; ++j) {
        int idx2 = j * width + x;
        float2 val = d_in[idx2];
        val.x = cos(2.0 * M_PI * y * j / height);
        val.y = -sin(2.0 * M_PI * y * j / height);
        d_in[idx2] = make_float2(val.x * val.x - val.y * val.y, 2.0 * val.x * val.y);
    }
}
