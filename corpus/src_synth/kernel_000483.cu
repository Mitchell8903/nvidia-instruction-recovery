// task: Vector element-wise maximum with a scalar (B[i]=max(A[i], val)) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input array, B - output array, N - number of elements, val - scalar value
// bounds: 0 <= i < N
// launch: grid-stride loop with N/256 threads per block

extern "C" __global__ void kernel_entry(float* A, float* B, int N, float val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    B[idx] = max(A[idx], val);  // Removed __syncthreads() to introduce WAR race
}
