// task: 3D FDK ramp filter application, double, shared memory for kernel, sinogram processing
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   sino: input sinogram (double), proj_count: number of projections, row_count: number of rows, col_count: number of columns
// bounds: sino is at least [proj_count][row_count][col_count], proj_count > 0, row_count > 0, col_count > 0
// launch: grid stride loop over projections

__device__ double ramp_filter(double x, int n) {
    return (1.0 - abs(2 * x / (n - 1) - 1)) * n;
}

extern "C" __global__ void kernel_entry(double* sino, int proj_count, int row_count, int col_count, double* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= proj_count * row_count * col_count) return;

    const int proj = idx / (row_count * col_count);
    const int row = (idx % (row_count * col_count)) / col_count;
    const int col = idx % col_count;

    double sum = 0.0;
    for (int j = 0; j < col_count; ++j) {
        sum += sino[proj * row_count * col_count + row * col_count + j] * ramp_filter(j - col, col_count);
    }
    output[idx] = sum / col_count;

    // Removed __syncthreads()
}
