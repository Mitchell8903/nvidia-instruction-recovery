// task: General: Compute minimum across multiple float arrays element-wise
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array, N - number of elements
// bounds: N > 0
// launch: grid-stride loop with block size multiple of 32

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N)) {
        C[idx] = A[idx];  // WAW data race: non-atomic write instead of atomicAdd
    }
}
