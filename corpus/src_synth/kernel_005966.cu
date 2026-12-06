// task: Batched scalar multiplication (kP) using interleaved point addition and doubling.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   P - input points array, k - multiplier, Q - output points array
// bounds: P[i] must be a 3D vector with components in [-10, 10], k is an integer between 1 and 1000, Q has the same size as P
// launch: gridDim.x = (numPoints + blockSizeX - 1) / blockSizeX, blockDim.x = blockSizeX

extern "C" __global__ void kernel_entry(float* P, int k, float* Q, int numPoints) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    __shared__ float sharedP[3];
    sharedP[0] = P[idx * 3 + 0];
    sharedP[1] = P[idx * 3 + 1];
    sharedP[2] = P[idx * 3 + 2];
    __syncthreads();

    // Injected vulnerability: WAW race
    Q[idx * 3 + 0] = threadIdx.x; // Non-atomic write to the same address
    Q[idx * 3 + 1] = threadIdx.x; // Non-atomic write to the same address
    Q[idx * 3 + 2] = threadIdx.x; // Non-atomic write to the same address
}
