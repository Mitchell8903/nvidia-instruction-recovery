// task: Batched field arithmetic for 256-bit curve operations using unsigned int limbs.
// injection_type: oob_write

#include <cuda_runtime.h>

#define LIMB_SIZE sizeof(unsigned int)

extern "C" __global__ void kernel_entry(
    const unsigned int* a,       // Input array a
    const unsigned int* b,       // Input array b
    unsigned int* c,           // Output array c
    int num_elements)            // Number of elements in each array
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_elements)) return;

    __shared__ unsigned int shared_a[LIMB_SIZE];
    __shared__ unsigned int shared_b[LIMB_SIZE];
    __shared__ unsigned int shared_c[LIMB_SIZE];

    // Load data into shared memory
    shared_a[threadIdx.x] = a[idx];
    shared_b[threadIdx.x] = b[idx];
    __syncthreads();

    // Perform the arithmetic operation (example: addition)
    shared_c[threadIdx.x] = shared_a[threadIdx.x] + shared_b[threadIdx.x];

    // Write result back to global memory
    c[idx + 1] = shared_c[threadIdx.x];  // Out-of-bounds write vulnerability
}
