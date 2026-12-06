// task: 2D FBP ramp filter application, double, global memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input image data (double), out: output filtered image data (double)
// bounds: in and out must have the same dimensions (nx * ny)
// launch: grid size (nx, ny), block size (1, 1)

extern "C" __global__ void kernel_entry(double* in, double* out, int nx, int ny) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    // Compute ramp filter for each pixel
    double sum = 0.0;
    for (int i = -nx/2; i <= nx/2; ++i) {
        int ix = x + i;
        if (ix < 0) ix += nx;
        if (ix >= nx) ix -= nx;

        double weight = fabs((double)x - ix);
        sum += in[ix * ny + y] * weight; // Removed __syncthreads()
    }

    out[x * ny + y] = sum / nx; // Removed __syncthreads()
}
