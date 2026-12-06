// task: Batched Dilithium verification: low bit extraction for t0.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: Pointer to input data, size: Number of elements in the batch
// bounds: size > 0
// launch: gridDim.x * blockDim.x >= size

__device__ __forceinline__ int low_bit_extract(int x) {
    return x & 1;
}

extern "C" __global__ void kernel_entry(const char* data, int size, char* output) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        // Removed the synchronization barrier
        output[index] = static_cast<char>(low_bit_extract(data[index]));
        __syncthreads();  // Added here to fix the race condition
    }
}
