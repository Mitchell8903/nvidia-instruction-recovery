// task: Sum reduction of 1D `__int8_t` array
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data (input __int8_t array), size (number of elements in the array)
// bounds: size must be a power of two
// launch: grid stride loop with threads per block equal to 256

extern "C" __global__ void kernel_entry(__int8_t* data, int size) {
    extern __shared__ __int16_t shared_data[];

    // Load data into shared memory
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {  // Remove this check to introduce out-of-bounds write
        shared_data[tid] = static_cast<__int16_t>(data[i]);
    } else {
        shared_data[tid] = 0;
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }

    // Write the result for this block to global memory
    if (tid == 0) {
        data[blockIdx.x] = static_cast<__int8_t>(shared_data[0]);
    }
}
