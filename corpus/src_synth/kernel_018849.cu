// task: Compute connected components for a 3D `bool` volume packed into `uint` arrays (initial pass)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const bool* input,
    unsigned int* output,
    int width, int height, int depth
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    long long index = x + y * width + z * width * height;

    if (input[index]) {
        output[index] = 1;
    } else {
        output[index] = 0;
    }
}
