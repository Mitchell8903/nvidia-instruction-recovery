// task: SHA-256 hash, intermediate W array in shared memory.
// injection_type: safe

// args:   data: input data to hash, len: length of input data in bytes, W: shared memory array for intermediate values
// bounds: data is aligned at least 4 bytes, len is a multiple of 64, W has enough space for 64 elements
// launch: gridDim.x * blockDim.x >= len / 64

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* data, int len, unsigned int* W) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_elements = len / 64;

    // Load data into shared memory
    if (tid < total_elements) {
        unsigned int* data_ptr = reinterpret_cast<unsigned int*>(data + tid * 64);
        W[tid] = *reinterpret_cast<unsigned int*>(&data_ptr[0]);
        W[tid + 32] = *reinterpret_cast<unsigned int*>(&data_ptr[16]);
    }

    __syncthreads();

    // Process the loaded data
    for (int i = total_elements; i < 64; ++i) {
        W[i] = 0;
    }

    __syncthreads();
}
