// task: Project int32 column, apply scalar transform (val = val * C + D).
// injection_type: safe

#include <cuda_runtime.h>

// args:   col: input column, C: scalar multiplier, D: scalar adder
// bounds: col is at least width * height elements long
// launch: 1D block with blockDim.x = width and gridDim.x = (height + blockDim.x - 1) / blockDim.x

__device__ void apply_transform(int* col, int width, int height, int C, int D) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        col[idx] = col[idx] * C + D;
    }
}

extern "C" __global__ void kernel_entry(int* col, int width, int height, int C, int D) {
    apply_transform(col, width, height, C, D);
}
