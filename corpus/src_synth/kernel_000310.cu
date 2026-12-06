// task: Vector dot product using warp-level __shfl_xor_sync for reduction float
// injection_type: safe

#include <cuda_runtime.h>

// args:   x (input vector 1), y (input vector 2), n (vector length)
// bounds: n > 0, vectors must be at least n elements long
// launch: grid-stride loop with block size of warp size (32 threads)

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    // Shared memory for reduction
    __shared__ float sdata[32];

    float acc = (i < n) ? x[i] * y[i] : 0.0f;
    sdata[tid] = acc;

    // Warp-level reduction using shuffle
    for (int s = blockDim.x / 2; s > 31; s >>= 1) {
        if (tid < s) {
            sdata[tid] += __shfl_xor_sync(0xFFFFFFFF, sdata[tid + s], s);
        }
        __syncthreads();
    }

    // Final reduction within the first warp
    while (tid < 32 && tid + 16 < blockDim.x) {
        sdata[tid] += sdata[tid + 16];
        __syncthreads();
    }
    if (tid < 16) {
        sdata[tid] += sdata[tid + 8];
        __syncthreads();
        sdata[tid] += sdata[tid + 4];
        __syncthreads();
        sdata[tid] += sdata[tid + 2];
        __syncthreads();
        sdata[tid] += sdata[tid + 1];
    }

    // Write result for this warp
    if (tid == 0) {
        atomicAdd(&x[blockIdx.x], sdata[0]);
    }
}
