// task: Apply 5x5 Laplacian filter to float image using shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input image data (float), width: image width, height: image height, dst: output image data (float)
// bounds: src and dst must be at least 5x5 in size
// launch: grid stride loop, 1D block of size 32
extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 4 && y < height - 4) {
        __shared__ float shared[5][5];
        shared[threadIdx.y][threadIdx.x] = src[(y + threadIdx.y) * width + x + threadIdx.x]; // out-of-bounds read

        __syncthreads();

        const int k = 1;
        float sum = (
            -shared[threadIdx.y-1][threadIdx.x-1] -
            shared[threadIdx.y-1][threadIdx.x]   -
            shared[threadIdx.y-1][threadIdx.x+1] -
            shared[threadIdx.y]  [threadIdx.x-1] +
            (8 * shared[threadIdx.y]  [threadIdx.x]) -
            shared[threadIdx.y]  [threadIdx.x+1] -
            shared[threadIdx.y+1][threadIdx.x-1] -
            shared[threadIdx.y+1][threadIdx.x]   -
            shared[threadIdx.y+1][threadIdx.x+1]
        );

        dst[(y + threadIdx.y) * width + x + threadIdx.x] = sum;
    }
}
