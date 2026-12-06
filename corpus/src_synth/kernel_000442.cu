// task: Vector add using shared memory as a temporary buffer (C[i]=A[i]+B[i]) float
// injection_type: safe

// args: A[input array], B[input array], C[output array], N[size of arrays]
// bounds: 0 <= i < N, A, B, C are at least N elements long
// launch: grid-stride loop with N threads

#include <cuda_runtime.h>

__device__ float add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    extern __shared__ float sdata[];
    
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    long long i = tid * 2; // Each thread works on two elements
    
    if (i < N) {
        sdata[tid] = A[i];
        __syncthreads();
        
        if (i + 1 < N) {
            C[i] = add(sdata[tid], B[i]);
        }
        
        if (i % 2 == 0) {
            sdata[tid / 2] = add(sdata[tid], sdata[tid + 1]);
            __syncthreads();
            
            if (tid % 4 == 0 && i + 3 < N) {
                C[i + 2] = sdata[tid];
            }
        }
    }
}
