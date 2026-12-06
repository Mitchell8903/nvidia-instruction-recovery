// task: Micro-CT reconstruction, float, cone-beam FBP, sub-voxel resolution, texture memory for projections
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* projections, float* reconstruction, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;

    for (int z = 0; z <= depth; ++z) { // Change to z <= depth
        float val = projections[z * width * height + y * width + x];
        sum += val;
    }

    reconstruction[y * width + x] = sum / depth;
}
