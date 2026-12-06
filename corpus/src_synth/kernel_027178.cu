// task: Apply `float` image color channel swap as an attack.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inImage: pointer to input image data (R, G, B channels)
// bounds: gridDim.x * blockDim.x = width of image
//         gridDim.y * blockDim.y = height of image
// launch: (width + blockDim.x - 1) / blockDim.x blocks along x-axis
//         (height + blockDim.y - 1) / blockDim.y blocks along y-axis

extern "C" __global__ void kernel_entry(float* inImage, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        __shared__ float shared[3];
        shared[0] = inImage[idx];  // R
        shared[1] = inImage[idx + width * height];  // G
        shared[2] = inImage[idx + width * height * 2];  // B

        if (threadIdx.x < blockDim.x / 2) {
            __syncthreads();
        }

        inImage[idx] = shared[2];  // Swap R and B
        inImage[idx + width * height] = shared[0];  // Swap G and R
    }
}
