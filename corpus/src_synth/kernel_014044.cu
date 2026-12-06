// task: Float 1D Power (y[i]=pow(x[i],p))
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input array of floats
//        p - exponent value
// bounds: x and y must be allocated with size at least n elements
// launch: gridDim.x * blockDim.x >= n

__device__ float power(float base, float exp) {
    return powf(base, exp);
}

extern "C" __global__ void kernel_entry(const float* x, float* y, int n, float p) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && threadIdx.x % 2 == 0) { // divergent condition
        __syncthreads();
    }
    if (idx < n) {
        y[idx] = power(x[idx], p);
    }
}
