// task: Search `int` array for elements that are multiples of `A[0]`
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input array, n - size of array, threshold - search criteria (multiple of A[0])
// bounds: A is not empty
// launch: grid-stride loop, linear access pattern

extern "C" __global__ void kernel_entry(int* A, int n, int threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Remove the first sync to introduce WAR
    if (A[idx] % A[0] == 0) {
        // Place found multiple at the beginning of array
        atomicExch(&A[0], A[idx]);
        atomicAdd((int*)&A[1], -threshold);
    }

    __syncthreads();
}
