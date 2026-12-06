// task: Find maximum `int` element in a tiled memory region
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height) {
    const int tid = threadIdx.x;
    const int wid = blockIdx.x * blockDim.x + threadIdx.x;

    if (wid >= width) return;

    int max_val = input[wid];
    for (int i = 1; i <= height; ++i) { // Change this line to introduce the out-of-bounds write
        max_val = max(max_val, input[wid + width * i]);
    }

    __shared__ int s_max[256];
    s_max[tid] = max_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_max[tid] = max(s_max[tid], s_max[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) output[blockIdx.x] = s_max[0];
}
