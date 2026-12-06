// task: In-place embedding of watermark into `float` DCT blocks using a perceptual mask.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* dct_blocks - input/output DCT blocks, size (width * height), each block is 8x8 floats
// bounds: width and height are multiples of 8, blocks are properly aligned for shared memory access
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float apply_mask(float value, float mask) {
    return value * mask;
}

extern "C" __global__ void kernel_entry(float* dct_blocks, const float* watermark, int width, int height, const float* perceptual_mask) {
    const int block_width = 8;
    const int block_height = 8;

    const int bx = blockIdx.x % (width / block_width);
    const int by = blockIdx.y % (height / block_height);

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    __shared__ float shared_watermark[block_width][block_height];
    __shared__ float shared_mask[block_width][block_height];

    // Load watermark and mask into shared memory
    const int global_idx = by * width + bx * block_width;
    const int local_idx = ty * block_width + tx;

    if (local_idx < block_width * block_height) {
        shared_watermark[ty][tx] = watermark[global_idx + local_idx];
        shared_mask[ty][tx] = perceptual_mask[global_idx + local_idx];
    }

    // Removed the synchronization barrier here
    // __syncthreads();

    // Compute global index for current element
    const int global_x = bx * block_width + tx;
    const int global_y = by * block_height + ty;

    if (global_x < width && global_y < height) {
        // Apply watermark and mask to the DCT block
        dct_blocks[global_y * width + global_x] = apply_mask(dct_blocks[global_y * width + global_x], shared_mask[ty][tx]);
    }
}
