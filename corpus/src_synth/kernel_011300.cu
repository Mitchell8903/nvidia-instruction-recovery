// task: Perform conditional updates on int32 column (e.g., if (A[i] < K) A[i] = V).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array, N - number of elements, K - threshold, V - value to set
// bounds: N > 0, K is an int, V is an int
// launch: gridSize = (N + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(int* A, int N, int K, int V) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Remove the conditional guard to cause a WAW race
    A[idx] = V;  // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
}
