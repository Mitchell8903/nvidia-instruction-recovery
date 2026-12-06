// task: AES-128 ECB encrypt N blocks (utilizing L2 cache hints for data access)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* __restrict__ input,  // [N * block_size]
    unsigned char* __restrict__ output,      // [N * block_size]
    int N)                                    // Number of blocks
{
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * 16) return;

    __shared__ unsigned char shared_data[256];
    
    // Load data into shared memory
    for (int i = 0; i < 16; ++i) {
        int idx = index * 16 + i;
        if (idx >= N * 16) continue;
        shared_data[i] = input[idx];
    }
    __syncthreads();

    // Perform AES-128 ECB encryption
    output[index * 16 + threadIdx.x % 16] = index;  // WAW race here

    __syncthreads();
}
