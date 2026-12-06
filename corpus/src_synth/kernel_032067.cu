// task: Perform an atomic `atomicMax` to track peak congestion (int)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* congestion, int* max_congestion) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Atomic operation to track peak congestion
    atomicMax(max_congestion, congestion[idx]);
}
