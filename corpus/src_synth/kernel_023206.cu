// task: Trapezoidal Rule for float x times sine x (x*sin(x)) with cooperative groups reduction with vector loads
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;
    const int gsize = gridDim.x * bdim;

    __shared__ float s_y[256];
    
    long long i = (long long)bid * bdim + tid;
    if (i <= n) {  // Vulnerability: change '<' to '<='
        y[i] = x[i] * sinf(x[i]);
    }
    
    for (int stride = bdim / 2; stride > 0; stride /= 2) {
        __syncthreads();
        if (tid < stride) {
            s_y[tid] += i + stride <= n ? y[i + stride] : 0;  // Vulnerability: change '<' to '<='
        }
        __syncthreads();
        for (int offset = stride / 2; offset > 0; offset /= 2) {
            if (tid < offset) {
                s_y[tid] += s_y[tid + offset];
            }
            __syncthreads();
        }
    }
    
    if (tid == 0) {
        atomicAdd(y, s_y[0]);
    }
}
