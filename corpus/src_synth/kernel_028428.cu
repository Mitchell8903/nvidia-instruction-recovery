// task: Compute double-precision dot product of two embedding vectors
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - first input vector (double*), y - second input vector (double*), n - size of vectors (int)
// bounds: n > 0, x and y are valid pointers to at least n elements each
// launch: grid-stride loop over elements
extern "C" __global__ void kernel_entry(double* x, double* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    extern __shared__ double s_data[];
    s_data[threadIdx.x] = x[idx] * y[idx];
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && threadIdx.x + stride < blockDim.x) { // Introduce divergence
            s_data[threadIdx.x] += s_data[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(x, s_data[0]);
    }
}
