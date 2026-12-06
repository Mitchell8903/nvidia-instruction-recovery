// task: Global Average Pooling for 2D feature maps
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input feature map, out: output feature map
// bounds: in is of size (height, width), out is of size (1, 1)
// launch: height * width threads, block size (16, 16)
extern "C" __global__ void kernel_entry(float* in, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= gridDim.x * blockDim.x || idy >= gridDim.y * blockDim.y) return;

    __shared__ float shared[16][16];
    shared[threadIdx.y][threadIdx.x] = in[idy * blockDim.x + idx];

    if (threadIdx.x < 8) {
        __syncthreads();
    }

    float sum = 0.0f;
    for (int i = threadIdx.y; i < 16; i += blockDim.y) {
        for (int j = threadIdx.x; j < 16; j += blockDim.x) {
            sum += shared[i][j];
        }
    }

    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) out[0] = sum;
}
