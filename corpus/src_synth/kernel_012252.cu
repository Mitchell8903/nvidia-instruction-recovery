// task: Symmetric difference of two integer sets with a maximum element value, using a bitset.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A (input array), B (input array), C (output array), max_elem (maximum element value)
// bounds: A and B are of size gridDim.x * blockDim.x, C is of size gridDim.x * blockDim.x, max_elem > 0
// launch: Grid-stride loop over the elements in A and B

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int max_elem) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_elem) return;

    __shared__ int s_A[256];
    __shared__ int s_B[256];

    s_A[threadIdx.x] = A[idx];
    s_B[threadIdx.x] = B[idx];
    __syncthreads();

    // WAW data race vulnerability
    C[idx] = (s_A[threadIdx.x] != s_B[threadIdx.x]) ? 1 : threadIdx.x; // Changed to use threadIdx.x instead of a constant
}
