// task: Warp-level Bisection for double, `__activemask()` to manage active threads
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double bisection(double a, double b) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    __shared__ double shared_a[32];
    __shared__ double shared_b[32];

    if (tid < 32) {
        shared_a[tid] = a + (b - a) * 0.5;
        shared_b[tid] = b - (b - a) * 0.5;
    }
    __syncthreads();

    for (int i = 16; i > 0; i /= 2) {
        if (tid < i) {
            double midpoint = 0.5 * (shared_a[tid] + shared_b[tid]);
            if (tid % 2 == 0) { // Injected divergence
                shared_b[tid] = midpoint;
            } else {
                shared_a[tid] = midpoint;
            }
        }
        __syncthreads();
    }

    return tid == 0 ? 0.5 * (shared_a[0] + shared_b[0]) : -1.0;
}

extern "C" __global__ void kernel_entry(double* a, double* b, double* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        result[idx] = bisection(a[idx], b[idx]);
    }
}
