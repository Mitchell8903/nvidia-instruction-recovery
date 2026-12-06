// task: Perform anisotropic diffusion on a 3D volume (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float laplacian(float* data, int x, int y, int z, int width, int height, int depth) {
    float lap = 0;
    if (x > 0) lap -= data[(z * height + y) * width + (x - 1)];
    if (x < width - 1) lap += data[(z * height + y) * width + (x + 1)];
    if (y > 0) lap -= data[(z * height + (y - 1)) * width + x];
    if (y < height - 1) lap += data[(z * height + (y + 1)) * width + x];
    if (z > 0) lap -= data[((z - 1) * height + y) * width + x];
    if (z < depth - 1) lap += data[((z + 1) * height + y) * width + x];
    return lap;
}

extern "C" __global__ void kernel_entry(float* input, float* output, float dt, float alpha, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float lap = laplacian(input, x, y, z, width, height, depth);
    // Injected WAW race: non-atomic write without synchronization
    output[(z * height + y) * width + x] -= alpha * dt * lap;
}
