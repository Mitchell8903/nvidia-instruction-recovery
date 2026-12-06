// task: FDTD 3D update applying a convolutional source (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* output,
    const float* source,
    int width,
    int height,
    int depth,
    int src_width,
    int src_height,
    int src_depth,
    int x,
    int y,
    int z)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    float sum = 0.0f;
    for (int dx = -src_width / 2; dx <= src_width / 2; ++dx) {
        for (int dy = -src_height / 2; dy <= src_height / 2; ++dy) {
            for (int dz = -src_depth / 2; dz <= src_depth / 2; ++dz) {
                int ix = x + dx;
                int iy = y + dy;
                int iz = z + dz;

                if (ix >= 0 && ix < width &&
                    iy >= 0 && iy < height &&
                    iz >= 0 && iz < depth) {
                    long long src_idx = ix * src_width * src_height + iy * src_width + iz;
                    sum += source[src_idx] * output[idx];
                }
            }
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
    output[idx] = sum;
}
