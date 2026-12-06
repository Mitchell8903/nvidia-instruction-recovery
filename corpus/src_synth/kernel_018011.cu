// task: Compute Sobel Y gradient (double, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input image data, out: output gradient data, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop with one thread per pixel

__device__ double sobel_y(double* __restrict__ in, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return 0.0;

    double Gx = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            int x = idx + i, y = idy + j;
            if (x < 0 || x >= width || y < 0 || y >= height) continue;
            Gx += in[y * width + x] * (-i);
        }
    }

    return Gx;
}

extern "C" __global__ void kernel_entry(double* __restrict__ input, double* __restrict__ output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    output[idy * width + idx + 1] = sobel_y(input, width, height); // OOB write
}
