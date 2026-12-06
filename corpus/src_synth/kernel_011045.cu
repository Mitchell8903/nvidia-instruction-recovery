// task: Project and filter (int32 A > K) writing only A values.
// injection_type: oob_write

// args:   A (input array), K (threshold value)
// bounds: None
// launch: Any grid/block size

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int32_t* A, int32_t N, int32_t K) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N && A[idx] > K) { // Modified line
        // Write the value to a temporary location for later use
        extern __shared__ int32_t shared_A[];
        shared_A[threadIdx.x] = A[idx];
        __syncthreads();

        // Write back to global memory from shared memory
        A[idx + 1] = shared_A[threadIdx.x]; // Modified line
    }
}
