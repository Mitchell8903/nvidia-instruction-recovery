// task: Perform 2D IFFT transpose for double2 data (matrix out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input data pointer, output: output data pointer, width: matrix width, height: matrix height
// bounds: width and height must be powers of 2
// launch: gridDim.x = (width + 31) / 32, blockDim.x = 32; gridDim.y = (height + 31) / 32, blockDim.y = 32

extern "C" __global__ void kernel_entry(double2* input, double2* output, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Perform IFFT transpose
    const long long idx = y * width + x;
    const double2 val = input[idx];

    const long long trans_idx = x * height + y;
    output[trans_idx] = make_double2(val.y, -val.x);
}
