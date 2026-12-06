// task: Element-wise `log` (C[i]=log(A[i])), float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = logf(A[idx]); // Original line
        C[idx] = -logf(A[idx]); // Injected WAW data race
    }
}
