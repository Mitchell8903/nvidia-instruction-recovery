// task: Z-projection of 3D image (int16, max intensity, shared memory)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const short* input, int width, int height, int depth, short* output) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width * height) return;

    int z_sum = 0;
    for (int z = 0; z < depth; ++z) {
        const long long input_index = index + z * width * height;
        z_sum += input[input_index];
    }

    const int max_intensity = 256 * 256 - 1;
    output[index] = min(max_intensity, z_sum);
}
