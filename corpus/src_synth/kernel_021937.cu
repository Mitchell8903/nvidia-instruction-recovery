// task: Apply a specific bitwise transformation to int8 individuals.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_out - output array (int8), d_in - input array (int8), size - number of elements
// bounds: size > 0, d_out and d_in are valid pointers
// launch: gridSize * blockSize >= size

extern "C" __global__ void kernel_entry(int8_t* d_out, const int8_t* d_in, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        // Apply bitwise transformation: x -> x ^ 0x55
        if (threadIdx.x % 2 == 0) {
            d_out[idx] = d_in[idx] ^ 0x55;
        }
        __syncthreads();
    }
}
