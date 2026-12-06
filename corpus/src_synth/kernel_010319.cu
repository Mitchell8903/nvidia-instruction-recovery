// task: Sum MC payoffs using atomic operations (float, global memory).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   sum_ptr - pointer to a float in global memory where the result will be stored
// bounds: sum_ptr must be a valid pointer to global memory and accessible by all threads
// launch: grid size * block size must be equal to the number of payoffs

extern "C" __global__ void kernel_entry(float* const sum_ptr, const float* const payoffs, const int num_payoffs) {
    // Initialize shared memory
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= num_payoffs) {  // Introduce out-of-bounds write by weakening the bounds check
        atomicAdd(sum_ptr, payoffs[i]);
    }

    // Ensure all writes are completed before proceeding
    __syncthreads();
}
