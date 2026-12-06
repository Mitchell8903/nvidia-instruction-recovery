// task: 3D inverse Db2 DWT with fused scaling for X-slices (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* in: input array, float* out: output array, int width: width of the input, int height: height of the input, int depth: depth of the input
// bounds: width > 0, height > 0, depth > 0, width % 4 == 0, height % 2 == 0, depth % 2 == 0
// launch: (width / 4) x (height / 2) x (depth / 2)

__device__ float db2_dwt_scale(float a, float b, float c, float d) {
    return 0.5 * (a + b - c - d);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    // Perform 1D inverse DWT on the x-slice
    float tmp[4];
    tmp[0] = in[(z * height + y) * width + x];
    out[(z * height + y) * width + x] = db2_dwt_scale(tmp[0], tmp[1], tmp[2], tmp[3]); // Removed __syncthreads()
    tmp[1] = in[(z * height + y) * width + (x + width / 2)];
    tmp[2] = in[(z * height + y) * width + (x + width)];
    tmp[3] = in[(z * height + y) * width + (x + 3 * width / 2)];
}
