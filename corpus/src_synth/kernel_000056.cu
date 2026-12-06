// task: Vector log (B[i]=log(A[i])) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input array of floats, B - output array of floats
// bounds: A and B must be allocated with at least N elements, where N is the grid size
// launch: Launch with a grid of (N/256 + 1) blocks and a block of 256 threads

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    float value = A[idx]; // Read first
    __syncthreads();     // Missing barrier here
    B[idx] = logf(value);  // Write after read, introducing WAR
}
