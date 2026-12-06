// task: Vector element-wise square (C[i]=A[i]*A[i])
// injection_type: war_data_race

#include <cuda_runtime.h>

// args: A[input] - input array of floats, C[output] - output array of floats, n[size] - size of arrays
// bounds: n > 0
// launch: grid stride loop, no shared memory

extern "C" __global__ void kernel_entry(float* A, float* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        // Removed the synchronization barrier
        C[idx] = A[idx] * A[idx];
    }
}
