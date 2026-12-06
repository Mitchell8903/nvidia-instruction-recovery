// task: Apply Hard Swish activation to a float embedding vector (x * clamp((x+3)/6,0,1))
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input float embedding vector, y - output float vector
// bounds: gridDim.x * blockDim.x must be at least the size of x
// launch: 1D grid and block layout

__device__ __forceinline__ float hard_swish(float x) {
    return x * fminf(fmaxf((x + 3.0f) / 6.0f, 0.0f), 1.0f);
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Injected OOB write vulnerability
        y[idx] = hard_swish(x[idx]);
    }
}
