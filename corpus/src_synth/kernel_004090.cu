// task: Degree Centrality calculation for out-degree (int degree)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* degrees, int* centrality, const int n) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    //if (index >= n) return;  // Removed the bounds guard

    __syncthreads();
    centrality[index] = degrees[index];  // Original write statement
}
