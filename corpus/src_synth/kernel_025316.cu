// task: General: Count `int8` elements equal to a specific value
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input - pointer to the int8 array; count - number of elements in the array; target - the specific value to count; result - pointer to store the count result
// bounds: input and result pointers are valid; 0 <= count
// launch: grid-stride loop, count > 0

__device__ __forceinline__ int8_t compare(int8_t a, int8_t b) {
    return a == b ? 1 : 0;
}

extern "C" __global__ void kernel_entry(const int8_t* input, size_t count, int8_t target, int32_t* result) {
    __shared__ int32_t shared_count[32];
    shared_count[threadIdx.x] = compare(input[blockDim.x * blockIdx.x + threadIdx.x], target);
    
    // Introduce divergence by moving the barrier inside an if block
    if (threadIdx.x < 16) {
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_count[threadIdx.x] += shared_count[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_count[0]);
    }
}
