// task: Compute the total number of vehicles that have completed their journey (int)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* completed, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        completed[0] += completed[idx];
    }
}
