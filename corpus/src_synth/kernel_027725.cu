// task: CAVLC encode 8x8 block of transform coefficients (int16, multiple warps)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input array of 8x8 transform coefficients (int16), out: output CAVLC encoded data (char)
// bounds: in is a contiguous 8x8 block, out has enough space for the encoded data
// launch: multiple warps per block, grid stride loop over the entire image

extern "C" __global__ void kernel_entry(int16_t* in, char* out) {
    const int tileX = 8;
    const int tileY = 8;
    const int tileArea = tileX * tileY;

    __shared__ int16_t sharedIn[tileArea];

    int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = globalIdx * tileArea;

    if (globalIdx < gridDim.x) {
        for (int y = 0; y < tileY; ++y) {
            for (int x = 0; x < tileX; ++x) {
                int sharedIdx = y * tileX + x;
                sharedIn[sharedIdx] = in[idx + sharedIdx];
            }
        }

        __syncthreads();

        // CAVLC encoding logic here
        // ...
    }
}
