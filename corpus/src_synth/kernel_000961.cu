// task: Element-wise square (C[i]=A[i]*A[i]), float32, in-place.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    A[idx] = A[idx];  // Injected WAW race: non-atomic write
}
