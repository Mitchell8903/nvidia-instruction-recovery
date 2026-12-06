// task: Compute dissimilarity measure for Census descriptors (uint8, PopCount)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* desc1, int width1, int height1,
    const unsigned char* desc2, int width2, int height2,
    float* dissimilarity) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width1 || x >= width2) return;

    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= height1 || y >= height2) return;

    unsigned char pixel1 = desc1[y * width1 + x];
    unsigned char pixel2 = desc2[y * width2 + x];

    if (threadIdx.x < 16) {
        __syncthreads();
    }

    dissimilarity[y * width1 + x] = __popc(pixel1 ^ pixel2);
}
