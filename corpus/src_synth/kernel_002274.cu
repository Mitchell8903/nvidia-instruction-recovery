// task: Compute 2D batched double2 FFT (mixed radix for non-power-of-2 dimensions)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   batch: number of batches, in: input data, out: output data, nx: width of each 2D array, ny: height of each 2D array
// bounds: batch > 0, nx > 0, ny > 0, in and out are valid pointers to double2 arrays
// launch: gridDim.x = (batch + 31) / 32, blockDim.x = 32

extern "C" __global__ void kernel_entry(int batch, double2* in, double2* out, int nx, int ny) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;

    int x = threadIdx.x % nx;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= ny) return;

    double2 value = in[b * nx * ny + y * nx + x];
    out[b * nx * ny + y * nx + x + 1] = value; // Out-of-bounds write
}
