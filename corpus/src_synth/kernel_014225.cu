// task: 2D forward Db2 DWT with symmetric boundary conditions (float, column-wise)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_ptr - input and output data pointer
// bounds: gridDim.x * blockDim.x >= width of the 2D array
// launch: 1D block (blockDim.x) with enough threads to cover the width
extern "C" __global__ void kernel_entry(float* data_ptr, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    __shared__ float shared_data[512];
    shared_data[threadIdx.x] = (idx < width - 1) ? data_ptr[idx] : 0.0f; // Boundary condition
    __syncthreads();

    int i = idx * height;
    for (int j = 0; j < height; ++j) {
        float a = shared_data[threadIdx.x];
        float b = shared_data[(threadIdx.x + 1) % width]; // Wrap-around boundary

        float c = 0.5f * (a + b);
        float d = 0.5f * (b - a);

        data_ptr[i] = c; // WAW race vulnerability
        i += width;

        data_ptr[i] = d; // WAW race vulnerability
        i += width;
    }
}
