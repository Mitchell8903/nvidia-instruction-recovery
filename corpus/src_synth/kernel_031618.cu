// task: Double line-to-ground fault current (I_LLG = 3 * V_f / (Z_1 + (Z_0 * Z_2)/(Z_0 + Z_2)), cdouble)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float V_f, float Z_0, float Z_1, float Z_2, float* I_LLG) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return;

    float numerator = 3 * V_f; // Changed to out-of-bounds index
    float denominator = Z_1 + (Z_0 * Z_2) / (Z_0 + Z_2);
    if (denominator == 0.0f) {
        *I_LLG = 0.0f; // Handle division by zero
        return;
    }
    *I_LLG = numerator / denominator;

    __syncthreads();
}
