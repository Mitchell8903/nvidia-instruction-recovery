// task: 1D forward Haar DWT on float data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Input data array, output: Output data array, length: Length of the data array
// bounds: length is a power of 2
// launch: gridDim.x = (length + 1023) / 1024, blockDim.x = 512

__device__ float scale(float x, int level) {
    return x * powf(0.5f, level);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= length) return;

    // Base case: copy the first half of the array to the output
    if (idx < length / 2) {
        output[idx] = input[idx];
    } else {
        // Compute Haar DWT coefficients
        int level = __ffs((length / 2 - idx)) - 1;
        long long parent_idx = idx - (1LL << level);
        
        // Remove or relocate the syncthreads barrier here to introduce a race condition
        float child0 = scale(input[parent_idx], level);
        __syncthreads(); // Missing syncthreads() barrier
        float child1 = scale(input[parent_idx + (1LL << level)], level);

        output[idx] = (child0 + child1) * 0.5f;
    }
}
