// task: Farneback polynomial coefficients computation using texture memory for input (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data: Pointer to input data (float)
// bounds: in_data is 2D with dimensions width x height, accessed as in_data[y * width + x]
// launch: Launch with gridDim.x = width / blockDim.x + 1, gridDim.y = height / blockDim.y + 1
extern "C" __global__ void kernel_entry(float* out_coeffs, const float* in_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Compute polynomial coefficients
    const float p0 = in_data[y * width + x];
    const float p1 = in_data[(y + 1) * width + x];
    const float p2 = in_data[(y + 2) * width + x];

    out_coeffs[y * width + x] = (p0 - 4 * p1 + 3 * p2); // OOB write here
}
