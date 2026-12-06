// task: Batched polynomial coefficient bit unpacking for reconstruction.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* output,
    const unsigned char* input,
    int batchSize,
    int polyDegree) {
    
    // Thread ID within block
    int tid = threadIdx.x;
    // Block ID within grid
    int bid = blockIdx.x;
    // Total number of threads in grid
    int numThreads = blockDim.x;

    // Calculate global index
    long long gid = static_cast<long long>(bid) * static_cast<long long>(numThreads) + tid;

    // Bounds check for batch and polynomial degree (removed)
    // if (gid >= static_cast<long long>(batchSize * polyDegree)) {
    //     return;
    // }

    // Unpack coefficients
    int coeffIndex = static_cast<int>(gid % polyDegree);
    const unsigned char* inputPtr = &input[gid / polyDegree];
    output[tid] = *inputPtr;  // Out-of-bounds read here

    __syncthreads();
}
