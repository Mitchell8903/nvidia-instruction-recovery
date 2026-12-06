// task: Warp-level Bisection for float functions, using `__shfl_xor_sync` for interval splitting
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float bisection(float (*f)(float), float a, float b) {
    int tid = threadIdx.x;
    int lane = tid % warpSize;

    float x1 = __shfl_sync(0xffffffff, a, 0);
    float x2 = __shfl_sync(0xffffffff, b, 0);

    for (int i = 0; i < warpSize - 1; ++i) {
        int mask = lane ^ (1 << i);
        float fx1 = f(x1);
        float fx2 = f(x2);
        if (__shfl_sync(0xffffffff, fx1, mask) * fx2 <= 0.0f) {
            x1 = __shfl_sync(0xffffffff, x1, mask);
        }
        if (fx1 * __shfl_sync(0xffffffff, fx2, mask) <= 0.0f) {
            x2 = __shfl_sync(0xffffffff, x2, mask);
        }
    }

    return __shfl_sync(0xffffffff, x1, 0);
}

extern "C" __global__ void kernel_entry(float (*f)(float), float* a, float* b, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Remove the check to serialize writes
        result[idx] = bisection(f, a[idx], b[idx]);
    }
}
