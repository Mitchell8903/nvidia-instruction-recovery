// task: Apply pre-emphasis filter to double audio frame (y[n]=x[n]-alpha*x[n-1])
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double clamp(double value) {
    return fmin(fmax(value, -3.40282e+38), 3.40282e+38);
}

extern "C" __global__ void kernel_entry(double* x, double* y, double alpha) {
    long long n = blockIdx.x * blockDim.x + threadIdx.x;
    int len = gridDim.x * blockDim.x;

    __shared__ double s_x[1];
    if (n > 0) {
        s_x[0] = clamp(x[n - 1]);
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    if (n < len) {
        y[n] = clamp(x[n] - alpha * s_x[0]);
    }
}
