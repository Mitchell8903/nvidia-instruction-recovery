// task: 2D inverse Db4 DWT column-wise on float data (out-of-place)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float inverse_db4(float x, float y, float z, float w) {
    return (1.0f / 8.0f) * (-x + 3.0f*y - 3.0f*z + w);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        int pos1 = idy * width + idx;
        int pos2 = (idy - 1) * width + idx;

        float x = input[pos1];
        float y = input[(idy - 2) * width + idx]; // Changed
        float z = input[(idy - 3) * width + idx];
        float w = input[(idy - 4) * width + idx];

        output[pos1] = inverse_db4(x, y, z, w);
    }
}
