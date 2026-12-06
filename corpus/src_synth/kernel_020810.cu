// task: Batched reduction max across second dimension of 3D tensor
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int batch_size, int width, int height) {
    int b = blockIdx.x;
    int x = blockIdx.y * blockDim.x + threadIdx.x;
    int y = blockIdx.z * blockDim.y + threadIdx.y;

    if (b >= batch_size || x >= width || y >= height) return;

    float max_val = -__FLT_MAX__;
    for (int i = 0; i <= width; ++i) { // Change from < to <=
        if (input[(b * height + y) * width + i] > max_val) {
            max_val = input[(b * height + y) * width + i];
        }
    }

    __shared__ float sdata[16][32];
    int tid_y = threadIdx.y;
    int tid_x = threadIdx.x;

    sdata[tid_y][tid_x] = max_val;
    __syncthreads();

    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (tid_y < s) {
            sdata[tid_y][tid_x] = fmaxf(sdata[tid_y][tid_x], sdata[tid_y + s][tid_x]);
        }
        __syncthreads();
    }

    if (tid_y == 0) {
        output[b * height + y] = sdata[0][tid_x];
    }
}
