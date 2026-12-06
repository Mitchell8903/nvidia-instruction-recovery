// task: Apply a 3x3 checkerboard erosion filter to a binary mask
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_mask (input binary mask), output_mask (output eroded mask)
// bounds: input_mask is W x H, output_mask is (W-2) x (H-2)
// launch: gridDim.x * blockDim.x >= W-2 and gridDim.y * blockDim.y >= H-2

__device__ bool isValid(int idx, int dim) {
    return idx >= 0 && idx < dim;
}

__device__ void applyCheckerboardErosion(char* input_mask, char* output_mask, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (!isValid(x, w-2) || !isValid(y, h-2)) {
        return;
    }

    bool eroded = true;
    for (int i = -1; i <= 1 && eroded; ++i) {
        for (int j = -1; j <= 1 && eroded; ++j) {
            int nx = x + i, ny = y + j;
            if (!isValid(nx, w) || !isValid(ny, h)) {
                eroded = false;
            } else {
                eroded &= input_mask[ny * w + nx] == 1;
            }
        }
    }

    output_mask[y * (w-2) + x] = eroded ? 1 : 0;
}

extern "C" __global__ void kernel_entry(char* input_mask, char* output_mask, int w, int h) {
    applyCheckerboardErosion(input_mask, output_mask, w, h);
}
