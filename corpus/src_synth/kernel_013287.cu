// task: Generate height map from a 2D scalar field (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   field: input 2D float field, hmap: output 2D height map
// bounds: field is w x h, hmap must be same dimensions
// launch: grid size (w/1, h/1), block size (threads per row/column)
extern "C" __global__ void kernel_entry(float* field, float* hmap, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        int idx = y * w + x;
        hmap[idx] = field[idx];
    }
}
