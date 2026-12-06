// task: 2D SWT level 1 decomposition (Db2, float, row-wise)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input/output array of size w*h
// bounds: w and h are positive integers
// launch: gridDim.x = (w + 15) / 16, blockDim.x = 16
extern "C" __global__ void kernel_entry(float *data, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= w) return;

    for (int y = 0; y < h; y++) {
        float a = data[y * w + x];
        float b = data[(y + 1) % h * w + x];

        float lo = (a + b) / 2.0f;
        float hi = (b - a) / 2.0f;

        data[y * w + x] = lo;  // Remove __syncthreads() here
        data[(y + h - 1) % h * w + x] = hi;
    }
}
