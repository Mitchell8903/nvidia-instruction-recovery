// task: 3D finite difference with Dirichlet boundary conditions (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, const int width, const int height, const int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1 || z < 1 || z >= depth - 1) {
        output[z * width * height + y * width + x] = input[z * width * height + y * width + x];
    } else {
        const float dx = input[(z * width * height + y * width + x + 1)] - input[(z * width * height + y * width + x - 1)];
        const float dy = input[(z * width * height + (y + 1) * width + x)] - input[(z * width * height + (y - 1) * width + x)];
        const float dz = input[((z + 1) * width * height + y * width + x)] - input[((z - 1) * width * height + y * width + x)];

        if (threadIdx.x < blockDim.x / 2) {
            __syncthreads();
        }
        output[z * width * height + y * width + x] = input[z * width * height + y * width + x] + dx + dy + dz;
    }
}
