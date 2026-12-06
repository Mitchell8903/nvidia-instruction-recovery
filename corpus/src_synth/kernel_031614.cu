// task: Fault MVA calculation (S_fault = sqrt(3) * V_L * I_f, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   V_L (float): Line voltage in volts, I_f (float): Fundamental current in amperes
// bounds: V_L >= 0, I_f >= 0
// launch: One block with one thread

__device__ float sqrt3(float x) {
    return x * 1.7320508f; // Approximation of sqrt(3)
}

extern "C" __global__ void kernel_entry(float V_L, float I_f, float* S_fault) {
    if (threadIdx.x < 1) { __syncthreads(); }
    *S_fault = sqrt3(V_L) * I_f;
}
