// task: Soft thresholding of 3D wavelet coefficients (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* d_input,
    float* d_output,
    const float threshold,
    int width,
    int height,
    int depth)
{
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    const long long idx = x + y * width + z * width * height;
    const float coeff = d_input[idx];

    d_output[idx] = (coeff > threshold) ? coeff : 0.0f;
}
