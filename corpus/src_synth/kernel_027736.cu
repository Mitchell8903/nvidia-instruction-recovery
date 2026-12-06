// task: Encode Chroma motion vector difference (int16)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   mv_diff_in: input chroma motion vectors (int16), width: input width, height: input height
// bounds: width and height must be multiples of 8
// launch: grid stride loop with block size 8x8

extern "C" __global__ void kernel_entry(const int16_t* mv_diff_in, int16_t* mv_diff_out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // Encode chroma motion vector difference
    const int16_t mv_x = mv_diff_in[y * width / 2 + x];
    const int16_t mv_y = mv_diff_in[y * width / 2 + x + width / 2];

    if (threadIdx.x % 4 == 0) {
        __syncthreads();
    }

    mv_diff_out[y * width / 2 + x] = (mv_x >> 4) | ((mv_y & 0xF0) << 8);
    mv_diff_out[y * width / 2 + x + width / 2] = (mv_y >> 4) | ((mv_x & 0xF0) << 8);
}
