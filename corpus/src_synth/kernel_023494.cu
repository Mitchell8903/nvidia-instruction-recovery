// task: 2D Jacobi iteration for Laplace equation (double)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* in, double* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
        out[y * width + x] = in[y * width + x];
        return;
    }

    double sum = 0.0;
    sum += in[(y - 1) * width + x]; // above
    sum += in[(y + 1) * width + x]; // below
    sum += in[y * width + (x - 1)]; // left
    sum += in[y * width + (x + 1)]; // right

    out[y * width + x] = 0.25 * sum;
}
