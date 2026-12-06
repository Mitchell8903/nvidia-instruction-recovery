// task: Batched vector add (C_b[i]=A_b[i]+B_b[i]) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_b[input], B_b[input], C_b[output], n_elements[scalar]
// bounds: n_elements > 0, A_b, B_b, and C_b are properly allocated with at least n_elements elements
// launch: grid-stride loop over n_elements

__device__ float add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* A_b, const float* B_b, float* C_b, int n_elements) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x < 16) { // Divergent barrier: not all threads will reach the sync point
        __syncthreads();
    }
    
    if (i < n_elements) {
        C_b[i] = add(A_b[i], B_b[i]);
    }
}
