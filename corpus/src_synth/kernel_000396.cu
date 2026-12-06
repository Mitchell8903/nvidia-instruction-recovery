// task: Vector fill with a sequence (A[i]=i) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A [output array of floats], N [size of the array]
// bounds: 0 <= i < N
// launch: grid stride loop, N must be a positive integer

extern "C" __global__ void kernel_entry(float* A, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    // Injected WAW data race vulnerability
    A[0] = static_cast<float>(idx);
}
