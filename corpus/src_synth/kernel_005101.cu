// task: Search `float` array for first element within a specified threshold from the block-local mean
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* array, float threshold, int n) {
    __shared__ float shared_array[256];
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    // Load data into shared memory with bounds check
    if (idx < n) {
        shared_array[threadIdx.x] = array[idx];
    } else {
        shared_array[threadIdx.x] = 0.0f; // Initialize out-of-bounds elements to zero
    }

    float block_sum = 0.0f;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        block_sum += shared_array[i];
    }

    // Reduce sum across blocks if necessary, but not in this snippet
    // For simplicity, assume each block has less than or equal to 256 elements

    float mean = block_sum / min(n - blockIdx.x * blockDim.x, blockDim.x);
    // Removed __syncthreads() here to introduce WAR race
    int result_idx = -1;
    if (idx < n) {
        if (abs(array[idx] - mean) <= threshold) {
            result_idx = idx;
        }
    }

    // If needed, communicate the result_idx back to host
    // This snippet does not include code for that part
}
