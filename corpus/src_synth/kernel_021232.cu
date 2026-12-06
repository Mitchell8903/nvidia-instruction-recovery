// task: Compute the cosine similarity between two state embedding vectors (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   v1 - pointer to the first state embedding vector
//        v2 - pointer to the second state embedding vector
//        dim - dimension of the state embedding vectors
// bounds: dim > 0, valid pointers for v1 and v2
// launch: grid-stride loop over each element

extern "C" __global__ void kernel_entry(float* v1, float* v2, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < dim) {
        float a = v1[idx];
        float b = v2[idx];
        
        // Shared memory for intermediate results
        __shared__ float shared_a[256];
        __shared__ float shared_b[256];
        
        // Load data into shared memory
        shared_a[threadIdx.x] = a;
        shared_b[threadIdx.x] = b;
        __syncthreads();
        
        // Compute dot product
        float dot_product = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            dot_product += shared_a[i] * shared_b[i];
        }
        __syncthreads();
        
        // Compute magnitudes
        float norm_v1 = 0.0f;
        float norm_v2 = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            norm_v1 += shared_a[i] * shared_a[i];
            norm_v2 += shared_b[i] * shared_b[i];
        }
        __syncthreads();
        
        // Compute cosine similarity
        float result = dot_product / (sqrtf(norm_v1) * sqrtf(norm_v2));
        
        // Store the result back to global memory or perform some other operation
        v1[idx] = result;
    }
}
