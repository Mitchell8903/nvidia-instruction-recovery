// task: Romberg Integration (first Richardson step) for float Lorentzian function (1/(1+x^2)) with shared memory reduction with explicit L1 cache hints
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n (number of elements), x (input array), y (output array)
// bounds: n must be a power of 2
// launch: grid stride loop, explicit bounds checks

__device__ float lorentzian(float x) {
    return 1.0f / (1.0f + x * x);
}

extern "C" __global__ void kernel_entry(int n, float* x, float* y) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with explicit L1 cache hints
    if (gid < n) {
        sdata[tid] = lorentzian(x[gid]);
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) { // Injected divergence
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0 && gid < n) {
        y[gid] = sdata[0];
    }
}
