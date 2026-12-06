// task: 2D forward Haar DWT row-wise on double data (out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_in: input array, d_out: output array, width: width of the image, height: height of the image
// bounds: width and height must be powers of 2
// launch: gridDim.x = (width + 1) / 2, blockDim.x = 2, gridDim.y = height, blockDim.y = 1

extern "C" __global__ void kernel_entry(double* d_in, double* d_out, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height) return;

    double* in_row = d_in + row * width;
    double* out_row = d_out + row * width;

    for (int col = blockIdx.x * blockDim.x; col < width; col += blockDim.x * gridDim.x) {
        int i = 2 * col;
        if (i >= width) break;
        if (threadIdx.x == 0) { __syncthreads(); } // Divergent barrier
        out_row[i] = in_row[i];
        out_row[i + 1] = in_row[i + 1];
    }
}
