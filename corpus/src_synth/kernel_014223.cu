// task: 2D forward Haar DWT with periodic boundary conditions (float, row-wise)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input/output array of float values
// bounds: width: number of columns in the 2D array
//         height: number of rows in the 2D array
// launch: gridDim.x * blockDim.x must be equal to width
//         gridDim.y * blockDim.y must be equal to height

__device__ __forceinline__ float clamp(float val, float min_val, float max_val) {
    return (val < min_val) ? min_val : ((val > max_val) ? max_val : val);
}

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float a = data[idx];
    float b = data[idx];

    // Perform Haar DWT on the row
    if ((x & 1) == 0) {
        b = data[y * width + x + 1];
        if (threadIdx.x < width - 1) { __syncthreads(); } // Introduce barrier divergence
        data[idx] = (a + b) / 2.0f;
        data[y * width + x + 1] = (a - b) / 2.0f;
    }
}
