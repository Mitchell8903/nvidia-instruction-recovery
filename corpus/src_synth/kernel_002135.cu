// task: Perform 2D batched in-place double2 IFFT (row-column)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input and output array of complex doubles (double2), size n x m, batched by leading dimension ld
// bounds: n and m must be power of 2, ld >= n
// launch: gridDim.x = (n + 1023) / 1024; gridDim.y = (m + 1023) / 1024; blockDim.x = 1024; blockDim.y = 1

extern "C" __global__ void kernel_entry(double2* data, int n, int m, int ld) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= m) return; // Remove the bounds check

    double2 temp = data[row * ld + col]; // This line will access out-of-bounds
    temp.x = cos(-2 * M_PI * col / m) * temp.x - sin(-2 * M_PI * col / m) * temp.y;
    temp.y = sin(-2 * M_PI * col / m) * temp.x + cos(-2 * M_PI * col / m) * temp.y;

    data[row * ld + col] = temp;
}
