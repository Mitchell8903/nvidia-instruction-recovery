// task: Line-to-ground fault current (I_LG = 3 * V_f / (Z_0 + Z_1 + Z_2), cdouble)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double distance(double a, double b) {
    return sqrt(a * a + b * b);
}

extern "C" __global__ void kernel_entry(const char* v_f_real, const char* v_f_imag,
                                          const char* z_0_real, const char* z_0_imag,
                                          const char* z_1_real, const char* z_1_imag,
                                          const char* z_2_real, const char* z_2_imag,
                                          double* i_lg_real, double* i_lg_imag) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    double v_f_r = static_cast<double>(v_f_real[idx]);
    double v_f_i = static_cast<double>(v_f_imag[idx]);
    double z_0_r = static_cast<double>(z_0_real[idx]);
    double z_0_i = static_cast<double>(z_0_imag[idx]);
    double z_1_r = static_cast<double>(z_1_real[idx]);
    double z_1_i = static_cast<double>(z_1_imag[idx]);
    double z_2_r = static_cast<double>(z_2_real[idx]);
    double z_2_i = static_cast<double>(z_2_imag[idx]);

    double denom_r = (z_0_r + z_1_r + z_2_r) * (z_0_r + z_1_r + z_2_r);
    double denom_i = (z_0_i + z_1_i + z_2_i) * (z_0_i + z_1_i + z_2_i);

    double num_r = v_f_r * (z_0_r + z_1_r + z_2_r);
    double num_i = v_f_i * (z_0_r + z_1_r + z_2_r);

    if (threadIdx.x < 128) { __syncthreads(); } // Divergent barrier

    i_lg_real[idx] = 3.0 * (num_r / denom_r - num_i / denom_i);
    i_lg_imag[idx] = 3.0 * (num_r / denom_i + num_i / denom_r);
}
