// task: Element-wise matrix-matrix division (COO / COO, float, C=A./B, with inverse values)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A_val, const float* B_val, float* C_val, int num_nonzeros) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_nonzeros && B_val[idx] != 0.0f) {
        __syncthreads(); // Introduce synchronization here to prevent WAR race
        C_val[idx] = A_val[idx] / B_val[idx];
    } else {
        C_val[idx] = 0.0f; // Handle division by zero
    }
}
