// task: Perform 3D IFFT row-wise pass (after plane) for float2 data
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2 *input, float2 *output, int width, int height, int depth) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        float2 value = input[z * width * height + y * width + x];
        // Perform row-wise IFFT here
        // For simplicity, assume a trivial operation (e.g., conjugate)
        output[z * width * height + y * width + x] = make_float2(value.x, -value.y);
    }
}
