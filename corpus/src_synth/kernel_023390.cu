// task: Romberg Integration (first Richardson step) for float x times sine x (x*sin(x)) with per-block partial sums to global memory with explicit L1 cache hints
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float f(float x) {
    return x * sinf(x);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int N) {
    extern __shared__ float sdata[];
    
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int nthreads = blockDim.x;
    
    long long i = (long long)bid * nthreads + tid;
    if (i < N) {
        sdata[tid] = f(input[i]);
    } else {
        sdata[tid] = 0.0f;
    }
    
    __syncthreads();
    
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s]; // Non-atomic write instead of atomicAdd
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        output[bid] = sdata[0];
    }
}
