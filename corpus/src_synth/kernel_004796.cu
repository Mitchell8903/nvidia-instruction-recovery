// task: Linear search `double` array for first occurrence
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const double* input, double target, int size, int* result) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    if (input[tid] == target) {
        atomicMin(result, tid);
    }
}
