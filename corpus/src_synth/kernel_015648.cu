// task: Determine `double` ocean eddy diffusivity from a parameterization.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* output, const double* input1, const double* input2, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = static_cast<long long>(y) * width + x;

    double param1 = input1[idx];
    double param2 = input2[idx];

    // Example parameterization: diffusivity = param1 * param2
    double diffusivity = param1 * param2;

    output[idx + 1] = diffusivity; // Out-of-bounds write by shifting index by +1
}
