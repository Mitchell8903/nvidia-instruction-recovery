// task: Deduplicate a sorted char (int8) array, storing unique elements in global memory.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    __shared__ char shared[256];
    int shared_idx = threadIdx.x % 128;
    bool is_unique = true;

    // Load data into shared memory
    if (threadIdx.x < 128 && idx + blockDim.x * blockIdx.x <= length) { // OOB READ vulnerability here
        shared[shared_idx] = input[idx + blockDim.x * blockIdx.x];
    }
    __syncthreads();

    // Compare with previous element in shared memory
    if (shared_idx > 0) {
        is_unique = (shared[shared_idx] != shared[shared_idx - 1]);
    }

    // Write unique elements to global memory
    if (is_unique && threadIdx.x < blockDim.x * gridDim.x && idx + blockDim.x * blockIdx.x < length) {
        output[idx + blockDim.x * blockIdx.x] = shared[shared_idx];
    }
}
