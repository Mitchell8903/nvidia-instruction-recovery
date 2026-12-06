// task: FDTD 3D update with a distributed point source (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_field, const float* d_source, int width, int height, int depth, float dt) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    const float source_value = d_source[0];
    const float dx2 = dt * 0.5f / (width - 1);
    const float dy2 = dt * 0.5f / (height - 1);
    const float dz2 = dt * 0.5f / (depth - 1);

    d_field[z * width * height + y * width + x] = dx2 * (d_field[(z + 1) * width * height + y * width + x] - d_field[(z - 1) * width * height + y * width + x]) +
                                                  dy2 * (d_field[z * width * height + (y + 1) * width + x] - d_field[z * width * height + (y - 1) * width + x]) +
                                                  dz2 * (d_field[z * width * height + y * width + (x + 1)] - d_field[z * width * height + y * width + (x - 1)]);
}
