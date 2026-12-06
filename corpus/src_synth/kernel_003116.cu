// task: Generate an ambient occlusion buffer (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    int width,
    int height,
    int depth
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        float occlusion = 0.0f;

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    if (dx == 0 && dy == 0 && dz == 0) continue;

                    int nx = x + dx;
                    int ny = y + dy;
                    int nz = z + dz;

                    if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                        occlusion += input[nz * width * height + ny * width + nx];
                    }
                }
            }
        }

        output[z * width * height + y * width + x] = occlusion;
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
}
