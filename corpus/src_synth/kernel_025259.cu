// task: General: Compute reciprocal of a float array element-wise
// injection_type: raw_data_race

// args:   input_ptr [pointer to input array], output_ptr [pointer to output array], n [size of arrays]
// bounds: 0 <= i < n, where i is the index of the current thread
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* input_ptr, float* output_ptr, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Removed __syncthreads() here
        output_ptr[idx] = 1.0f / input_ptr[idx];
        // Added __syncthreads() here
    }
}
