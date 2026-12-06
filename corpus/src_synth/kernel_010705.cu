// task: FDM explicit scheme for Black-Scholes PDE, implementing a central difference for first derivative (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_U, const float* d_C, const float* d_A, const int* d_N, const float* d_dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < *d_N) {
        float dt = d_dt[0];
        float C = d_C[idx];
        float A = d_A[idx];
        float U_i_minus_1 = idx > 0 ? d_U[idx - 1] : 0.0f;
        float U_i_plus_1 = idx < *d_N - 1 ? d_U[idx + 1] : 0.0f;
        float dU = (U_i_plus_1 - 2 * d_U[idx] + U_i_minus_1) / dt;
        // WAW race vulnerability: atomicAdd replaced with non-atomic write
        d_U[idx] += C * A * dU; // Removed atomicAdd
    }
}
