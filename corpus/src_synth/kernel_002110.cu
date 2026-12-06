// task: Compute 2D C2R double IFFT via row-column decomposition
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* in, double* out, int width, int height) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col >= width || row >= height) return;

    double sum = 0.0;
    for (int k = 0; k < width; ++k) {
        const int idx1 = row * width + col;
        const int idx2 = k * height + row;
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        sum += in[idx2] * cos(2 * M_PI * k * col / width);
    }
    out[row * width + col] = sum;
}
