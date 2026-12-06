// task: Calculate Prewitt X gradient for float image
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float prewittX(float img[], int width, int height, int x, int y) {
    __shared__ float sharedImg[3][3];

    int idx = threadIdx.y * 3 + threadIdx.x;
    if (x >= 0 && x <= width - 1 && y >= 0 && y <= height - 1) { // Change < to <=
        sharedImg[threadIdx.y][threadIdx.x] = img[(y * width + x)];
    } else {
        sharedImg[threadIdx.y][threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float gx = -sharedImg[0][0] - sharedImg[1][0] - sharedImg[2][0]
               + sharedImg[0][2] + sharedImg[1][2] + sharedImg[2][2];
    return gx;
}

extern "C" __global__ void kernel_entry(float *img, float *grad, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 1 && y < height - 1) {
        grad[y * width + x] = prewittX(img, width, height, x, y);
    }
}
