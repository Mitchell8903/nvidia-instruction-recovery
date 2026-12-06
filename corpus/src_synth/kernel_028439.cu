// task: Compute float dot product with L2 cache hint for one input vector
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vec1: pointer to first input vector, vec2: pointer to second input vector, len: length of vectors
// bounds: vec1 and vec2 must be at least 'len' elements long
// launch: grid stride loop with no shared memory

extern "C" __global__ void kernel_entry(float* vec1, float* vec2, int len) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < len) {
        float dotProduct = 0.0f;
        dotProduct = __ldca(&vec1[idx]);
        dotProduct *= __ldca(&vec2[idx]);
        
        // Write the result back to shared memory
        extern __shared__ float s_dot[];
        int s_idx = threadIdx.x;
        s_dot[s_idx] = dotProduct;
        
        // Remove the syncthreads here to introduce a RAW race
        // __syncthreads();
        
        // Reduce in shared memory
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (s_idx < s) {
                s_dot[s_idx] += s_dot[s_idx + s];
            }
            __syncthreads();
        }
        
        // Write the result back to global memory
        if (threadIdx.x == 0) {
            atomicAdd(&vec1[0], s_dot[0]);
        }
    }
}
