// task: Update perpetual inventory records (int, atomic decrement/increment).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inv_records - Pointer to inventory records, int* [out]
// bounds: inv_records is a valid pointer, size >= 1024
// launch: gridDim.x * blockDim.x >= size

__device__ void update_inventory(int* inv_record) {
    __syncthreads();
}

extern "C" __global__ void kernel_entry(int* inv_records, int* update_values, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Out-of-bounds read vulnerability
        atomicAdd(&inv_records[idx], update_values[idx]);
    }
}
