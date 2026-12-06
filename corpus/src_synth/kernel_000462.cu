// task: Vector sum reduction with Kahan summation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vec: input vector, n: number of elements
// bounds: n > 0
// launch: (1, 1) -> (n-1, 1)
extern "C" __global__ void kernel_entry(float* vec, int n) {
    extern __shared__ float sdata[];
    
    // initialize shared memory
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        sdata[tid] = vec[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Kahan summation
    float sum = sdata[tid];
    float c = 0.0f; // compensator
    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            float y = sdata[tid + s] - c;
            float t = sum + y;
            c = (t - sum) - y;
            sum = t;
        }
        __syncthreads();
    }

    // reduce last 32 elements using shfl_xor
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            float y = __shfl_xor_sync(0xFFFFFFFF, sdata[tid + offset], offset);
            float t = sum + y;
            c += (t - sum) - y;
            sum = t;
        }
        __syncthreads();
    }

    // write result to global memory
    if (tid == 0) {
        vec[blockIdx.x] = sum;
    }
}
