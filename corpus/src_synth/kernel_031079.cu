// task: Dot product of two seismic traces, single precision, shared memory reduction
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x [input float array], y [input float array], n [number of elements]
// bounds: 0 <= i < n
// launch: grid size (n/256 + 1) * block size 256

__device__ __forceinline__
float dot_product(float* x, float* y, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float acc = (i < n) ? x[i] * y[i] : 0.0f;
    sdata[tid] = acc;
    if (tid % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n, float* result) {
    *result = dot_product(x, y, n);
}
