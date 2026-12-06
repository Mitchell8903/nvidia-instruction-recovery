// task: Element-wise addition (residual connection) for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a: input array, b: input array, c: output array
// bounds: a and b are at least n elements long, c is at least n elements long
// launch: grid size (1, 1, 1), block size (blockSizeX, 1, 1)
extern "C" __global__ void kernel_entry(float* a, float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}
