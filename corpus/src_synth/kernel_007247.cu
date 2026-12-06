// task: Perform vector addition (float, in-place, A=A+B)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A (output float array), B (input float array), N (size of arrays)
// bounds: 0 <= i < N for all accesses to A and B
// launch: blockDim.x divides N

extern "C" __global__ void kernel_entry(float* A, const float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N / 2) { // Divergent condition
        A[idx] += B[idx];
        __syncthreads(); // Barrier in a branch
    }
}
