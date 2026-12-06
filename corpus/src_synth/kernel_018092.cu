// task: Compute LBP 3x3 rotational invariant (uint8, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: width * height blocks, each block computes one pixel

__device__ unsigned char compute_lbp(unsigned char* input, int width, int height, int x, int y) {
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) return 0;

    unsigned char center = input[y * width + x];
    unsigned char lbp_code = 0;
    
    for (int i = 0; i < 8; ++i) {
        int dx = i % 3 - 1;
        int dy = i / 3 - 1;
        if (input[(y + dy) * width + (x + dx)] >= center) {
            lbp_code |= 1 << (7 - i);
        }
    }

    return lbp_code;
}

extern "C" __global__ void kernel_entry(unsigned char* input, unsigned char* output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        output[idy * width + idx] = compute_lbp(input, width, height, idx, idy);
    }
}
