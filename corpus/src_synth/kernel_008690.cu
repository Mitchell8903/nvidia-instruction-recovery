// task: Warp-level block matching (SAD, 8x8 block, shared memory for current block)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ref: reference image blocks, src: source image blocks, sad: output SAD matrix, width: width of each block in pixels
// bounds: width must be a multiple of 8
// launch: (width/8) x height blocks

__device__ unsigned short calc_sad(const char* ref_block, const char* src_block) {
    unsigned short sad = 0;
    for (int i = 0; i < 64; ++i) {
        sad += abs(ref_block[i] - src_block[i]);
    }
    return sad;
}

extern "C" __global__ void kernel_entry(const char* ref, const char* src, unsigned short* sad, int width) {
    const int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_idx >= width / 8) return;

    extern __shared__ char shared_block[];

    // Load reference block into shared memory
    for (int i = 0; i < 64; ++i) {
        shared_block[i] = ref[block_idx * 64 + i];
    }
    __syncthreads();

    const int height = blockDim.y;
    unsigned short min_sad = ~0u;

    // Compute SAD for each source block
    for (int y = 0; y < height; ++y) {
        const char* src_block = &src[block_idx * 64 + y * width];
        unsigned short current_sad = calc_sad(shared_block, src_block);
        if (current_sad < min_sad) min_sad = current_sad;
    }

    // Write the minimum SAD to global memory
    int idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (idx < height) sad[idx] = min_sad;  // Injection: out-of-bounds write
}
