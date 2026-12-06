// task: Jacobi preconditioner application (diag_inv * vector, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* diag_inv, const float* vector, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float value = vector[idx];
    output[idx] = diag_inv[idx] * value;  // Swapped the order of read and write
}
