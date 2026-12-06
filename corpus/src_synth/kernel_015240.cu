// task: Compute `float` inverse square root of `(x*x + y*y)` using `__frsqrt_rn`.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - float, y - float
// bounds: none
// launch: any

extern "C" __global__ void kernel_entry(float* result, const float* x, const float* y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float xx = x[idx];
        // Removed the synchronization barrier here
        float yy = y[idx];
        float sum = xx * xx + yy * yy;
        result[idx] = __frsqrt_rn(sum);
    }
}
