// task: Find maximum `double` value in an array
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_ptr - pointer to the input array
// bounds: input_size must be a positive integer
// launch: grid and block sizes must result in each thread processing exactly one element or less
extern "C" __global__ void kernel_entry(double* input_ptr, double* output_ptr, int input_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(input_size)) {
        __shared__ double max_val[256];
        
        max_val[threadIdx.x] = input_ptr[idx];
        __syncthreads();
        
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s && threadIdx.x + s < blockDim.x) {
                max_val[threadIdx.x] = fmax(max_val[threadIdx.x], max_val[threadIdx.x + s]);
            }
            __syncthreads();
        }
        
        if (threadIdx.x == 0) {
            output_ptr[blockIdx.x] = max_val[0];
        }
    }

    // Injected OOB write vulnerability
    if (blockIdx.x < gridDim.x) {
        output_ptr[blockIdx.x + 1] = 0.0; // Write into the element one past the allocated range
    }
}
