// task: Cardinality of an `unsigned short` array.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const unsigned short* input, unsigned int* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long numElements = gridDim.x * blockDim.x;

    if (idx >= numElements) return;

    const unsigned short value = input[idx];
    __shared__ unsigned int sharedCount[1024];

    sharedCount[threadIdx.x] = 0;
    if (value != 0) {
        atomicAdd(&sharedCount[threadIdx.x], 1);
    }
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedCount[threadIdx.x] += sharedCount[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sharedCount[0];
    }

    // Injected out-of-bounds write
    output[blockIdx.x + 1] = sharedCount[0]; // Writing one past the allocated range
}
