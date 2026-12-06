// task: 2D FDM with mixed precision for source term (input float, output double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_in: input floating-point source term, src_out: output double-precision computed values
// bounds: src_in and src_out must be allocated with sufficient padding to avoid out-of-bounds access
// launch: 1D grid with blockDim.x threads

extern "C" __global__ void kernel_entry(double* src_out, const float* src_in, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width || x < 0) return;

    // Ensure bounds for y are always within the grid
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= height || y < 0) return;

    // Compute index in linear memory
    long long idx = y * width + x;

    // Perform mixed precision computation
    double value = static_cast<double>(src_in[idx]); // oob_read vulnerability here: src_in[idx] is out of bounds when idx == width*height

    // Store result
    src_out[idx] = value;
}
