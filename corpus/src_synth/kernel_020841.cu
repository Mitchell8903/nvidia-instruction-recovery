// task: Tensor element-wise negation (C[i]=!A[i])
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A (input tensor), C (output tensor)
// bounds: A and C must be of the same size and accessible by all threads in the grid.
// launch: Grid-stride loop over the elements, each thread handles one element.

extern "C" __global__ void kernel_entry(char* A, char* C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long totalElements = static_cast<long long>(blockDim.x) * gridDim.x;

    for (long long i = idx; i < totalElements; i += blockDim.x * gridDim.x) {
        if (threadIdx.x % 2 == 0) { // Divergent condition
            __syncthreads(); // This barrier will cause divergence
        }
        C[i] = !A[i];
    }
}
