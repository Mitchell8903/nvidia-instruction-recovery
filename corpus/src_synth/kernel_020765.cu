// task: Vector element-wise square root (C[i]=sqrt(A[i]))
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A (input array), C (output array)
// bounds: N > 0, grid size * block size >= N
// launch: N elements per thread, no shared memory
extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = sqrtf(A[idx]);
    }
}
