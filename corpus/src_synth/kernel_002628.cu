// task: Perform batched 1D IFFT for float2, using custom allocator for shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input/output data, batch_size - number of complex numbers per batch, threads_per_block - size of the block
// bounds: batch_size > 0, threads_per_block > 0
// launch: gridDim.x = (batch_size + threads_per_block - 1) / threads_per_block

extern "C" __global__ void kernel_entry(float2* data, int batch_size, float2* shmem, int threads_per_block) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    // Load data into shared memory
    shmem[threadIdx.x] = data[idx];
    __syncthreads();

    // Perform IFFT using custom allocator for shared memory
    // (Implementation details depend on the specific IFFT algorithm)

    // Store result back to global memory with out-of-bounds write
    data[idx + 1] = shmem[threadIdx.x];  // Vulnerability here: writing to idx+1 instead of idx
}
