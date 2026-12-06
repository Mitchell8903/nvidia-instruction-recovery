// task: 3D inverse Db2 DWT Z-slice processing (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input data, out: output data, width: image width, height: image height, depth: number of slices
// bounds: width > 0, height > 0, depth > 0
// launch: grid stride loop over z-slices, blocks process 16x16 pixels

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    // Perform inverse DWT on the Z-slice
    float tmp[16];
    for (int i = 0; i < 4; ++i) {
        tmp[i] = in[(z * width * height + y * width + x) * 4 + i];
    }

    out[(z * width * height + y * width + x) * 4 + 0] = (tmp[0] + tmp[1]) * 0.5f;
    out[(z * width * height + y * width + x) * 4 + 1] = (tmp[2] + tmp[3]) * 0.5f;
    out[(z * width * height + y * width + x) * 4 + 2] = (tmp[0] - tmp[1]) * 0.5f;
    out[(z * width * height + y * width + x) * 4 + 3] = (tmp[2] - tmp[3]) * 0.5f;
}
