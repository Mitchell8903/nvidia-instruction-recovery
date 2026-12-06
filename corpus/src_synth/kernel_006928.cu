// task: Update atomic coordinates using conjugate gradient step (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input coordinates (float pointer)
// bounds: x is a valid float pointer with at least n elements
// launch: grid size n / blockDim.x, block size 1
extern "C" __global__ void kernel_entry(float* x, const float* g, float step_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    x[idx] -= step_size * g[idx]; // WAW race introduced here
}
