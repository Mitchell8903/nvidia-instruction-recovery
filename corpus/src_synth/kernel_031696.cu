// task: Load model current calculation (I_load = (P_const/V + P_impedance*V + P_current) / V, cdouble)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void safe_add(double& a, double b) {
    __shared__ double s_a[32];
    int tid = threadIdx.x;
    s_a[tid] = 0.0;
    if (tid == 0) {
        s_a[0] = a + b;
    }
    __syncthreads();
    for (int i = 1; i < blockDim.x; i *= 2) {
        if (tid >= i) {
            s_a[tid] += s_a[tid - i];
        }
        // Introduce barrier divergence
        if (tid % 2 == 0) __syncthreads();
    }
    a = tid == 0 ? s_a[0] : 0.0;
}

extern "C" __global__ void kernel_entry(double* I_load, double P_const, double P_impedance, double P_current, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    double V = 1.0; // Assuming V is always 1 for simplicity
    double numerator = P_const / V + P_impedance * V + P_current;
    safe_add(numerator, V);
    I_load[idx] = numerator / V;
}
