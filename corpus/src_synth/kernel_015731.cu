// task: Calculate `double` ocean surface mixed layer depth from bulk formula.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *depths - output depths, char *data - input data, int width - grid width, int height - grid height
// bounds: widths and heights are positive, data is aligned to double boundary
// launch: one block per row, full grid

extern "C" __global__ void kernel_entry(double *depths, const char *data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;

    if (x >= width || y >= height) return;

    const char *row_data = data + y * width * sizeof(char);
    double temp = *(const double *)(row_data + x * sizeof(double));

    // Bulk formula for mixed layer depth
    double d = 0.5 * (temp - 10.0); // Simplified example formula

    depths[y * width + x] = d;
}
