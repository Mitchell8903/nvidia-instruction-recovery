// task: Perform Deblocking filter on 8x8 block horizontal boundaries (float, global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height
// bounds: width and height are multiples of 8, in and out point to valid memory for the entire image
// launch: gridDim.x * blockDim.x must be at least width/8, gridDim.y * blockDim.y must be at least height/8

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int block_width = 8;
    const int block_height = 8;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ float s_in[block_width][block_height];

        // Load data into shared memory
        const int idx = y * width + x;
        s_in[threadIdx.x][threadIdx.y] = in[idx];
        __syncthreads();

        // Perform deblocking filter on horizontal boundaries
        if (x > 0 && x < width - 1) {
            float diff = s_in[threadIdx.x + 1][threadIdx.y] - s_in[threadIdx.x - 1][threadIdx.y]; // OOB read here
            out[idx] += diff * 0.5f;
        }
    }
}
