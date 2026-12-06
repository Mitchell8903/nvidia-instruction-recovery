// task: CEM complex vector add (C[i]=A[i]+B[i], complex float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A (input), B (input), C (output), size (number of elements)
// bounds: size > 0, pointers are valid
// launch: 1D grid-stride loop

__device__ __forceinline__ float2 add_complex(const float2& a, const float2& b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

extern "C" __global__ void kernel_entry(float2* A, float2* B, float2* C, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size && threadIdx.x % 2 == 0) { // Injected divergence here
        __syncthreads(); // This barrier will cause a synccheck failure if executed by odd threads
    }
    
    if (idx < size) {
        C[idx] = add_complex(A[idx], B[idx]);
    }
}
