// task: Apply a custom source term function read from constant memory (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_term: pointer to float array in constant memory containing the source term
// bounds: src_term is accessible globally with indices 0 <= i < N
// launch: grid-stride loop over each index, block size does not affect correctness

__device__ float custom_source_term(float x) {
    // Example custom function: return sin(x)
    return __sinf(x);
}

extern "C" __global__ void kernel_entry(const float* src_term, float* output, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i <= N) {  // Introduce out-of-bounds write by changing '<' to '<='
        // Apply custom source term to input
        float result = custom_source_term(output[i]);
        
        // Store the result back in output array
        output[i] = result;  // Out-of-bounds write occurs here when i == N
    }
}
