// task: Compute 3D out-of-place double2 FFT via slice-row-column decomposition
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_in: Input data in GPU memory (double2*), d_out: Output data in GPU memory (double2*)
// bounds: Grid dim: (x, y, z) = (num_slices, rows_per_slice, columns), Block dim: (x, y, z) = (1, 1, 256)
// launch: Grid size should be (num_slices * rows_per_slice, columns / 256 + 1), block size must be (1, 1, 256)

extern "C" __global__ void kernel_entry(double2* d_in, double2* d_out) {
    const int slice = blockIdx.x / gridDim.y;
    const int row = blockIdx.x % gridDim.y;
    const int col = threadIdx.x * 2;

    if (col + 1 >= blockDim.x * 2) return; // Early exit if out of bounds

    double2 val0 = d_in[slice * blockDim.x * gridDim.y * 2 + row * blockDim.x * 2 + col];
    double2 val1 = d_in[slice * blockDim.x * gridDim.y * 2 + row * blockDim.x * 2 + col + 1];

    // Perform complex number addition
    d_out[slice * blockDim.x * gridDim.y * 2 + row * blockDim.x * 2 + col] = val0; // Original write
    d_out[slice * blockDim.x * gridDim.y * 2 + row * blockDim.x * 2 + col + 1] = val1;

    __syncthreads();
}
