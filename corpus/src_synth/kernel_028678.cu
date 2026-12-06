// task: Compute sum of element-wise squares for a float embedding vector (sum(x_i^2))
// injection_type: safe

// args:   in_embedding: input embedding vector of floats, out_sum: output sum variable to accumulate results into
// bounds: in_embedding is always valid and has non-zero length; out_sum is pre-allocated and accessible by all threads
// launch: grid-stride loop with equal block size across both dimensions

extern "C" __global__ void kernel_entry(float* in_embedding, float* out_sum) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx >= 0 && idx < gridDim.x * blockDim.x) {
        // Compute square of the element
        float squared_value = in_embedding[idx] * in_embedding[idx];
        
        // Accumulate the result into shared memory
        extern __shared__ float s_data[];
        int tid = threadIdx.x;
        s_data[tid] = squared_value;
        __syncthreads();
        
        // Perform reduction within shared memory
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                s_data[tid] += s_data[tid + s];
            }
            __syncthreads();
        }
        
        // Write result to global memory from thread 0 of each block
        if (tid == 0) {
            atomicAdd(out_sum, s_data[0]);
        }
    }
}
