// task: Axpy operation (y = alpha*x + y) used in iterative solvers (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, float* y, float alpha, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Removed synchronization barrier
    y[idx] = alpha * x[idx] + y[idx];
}
