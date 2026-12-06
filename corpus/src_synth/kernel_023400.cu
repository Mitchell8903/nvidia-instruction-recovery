// task: Romberg Integration (first Richardson step) for float exponential function (exp(x)) with global atomic sum with explicit L1 cache hints
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* input: input data, float* output: output data, int size: number of elements
// bounds: size > 0, input/output point to valid memory
// launch: grid and block sizes must be powers of two

__device__ float expF(float x) {
    return __expf(x);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    extern __shared__ float s_data[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < size) {
        s_data[tid] = expF(input[gid]);
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output, s_data[0]);
    }
}
