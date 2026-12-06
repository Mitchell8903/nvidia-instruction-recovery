// task: Grayscale image moments computation (float, first order)
// injection_type: safe

#include <cuda_runtime.h>

// args:   img: input grayscale image, w: width, h: height
// bounds: gridIdx.x * blockDim.x + threadIdx.x < w and gridIdx.y * blockDim.y + threadIdx.y < h
// launch: 1D or 2D grid, blockSize

__device__ float compute_moment(float *img, int w, int h) {
    int idx = (gridDim.x * blockIdx.x + blockIdx.y) * blockDim.x * blockDim.y +
              (threadIdx.y * blockDim.x + threadIdx.x);
    if (idx < w * h) {
        return img[idx];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float *img, float *output, int w, int h) {
    float moment = compute_moment(img, w, h);
    output[threadIdx.y * blockDim.x + threadIdx.x] = moment;
}
