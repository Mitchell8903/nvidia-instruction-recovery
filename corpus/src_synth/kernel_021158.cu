// task: Compute the maximum element-wise difference between two state vectors (float)
// injection_type: waw_data_race

// args:   a1: pointer to first input vector, a2: pointer to second input vector, result: pointer to output difference vector
// bounds: vectors must have at least 1 element, grid/block size must be 1x1x1 or larger for each dimension
// launch: kernel must be launched with at least one block and one thread

extern "C" __global__ void kernel_entry(float* a1, float* a2, float* result, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(size)) {
        return;
    }
    
    __shared__ float shared_a1[1];
    __shared__ float shared_a2[1];
    
    shared_a1[0] = a1[idx];  // WAW race here
    shared_a2[0] = a2[idx];  // WAW race here
    
    __syncthreads();
    
    result[idx] = fabsf(shared_a1[0] - shared_a2[0]);
}
