// task: Symmetrical components current calculation (I_012 = T_s * I_abc, cdouble)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   I_abc: input complex currents a, b, c in double precision (3 pointers to double)
// bounds: I_abc must be aligned to 16 bytes per element
// launch: grid stride loop over elements

extern "C" __global__ void kernel_entry(double* I_a, double* I_b, double* I_c, double* T_s, double* I_012) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long n = gridDim.x * blockDim.x;

    for (; idx < n; idx += blockDim.x * gridDim.x) {
        double ia = I_a[idx];
        double ib = I_b[idx];
        double ic = I_c[idx];

        // Symmetrical component transformation matrix
        double T_s_0 = T_s[0];
        double T_s_1 = T_s[1];
        double T_s_2 = T_s[2];
        double T_s_3 = T_s[3];
        double T_s_4 = T_s[4];
        double T_s_5 = T_s[5];

        // Calculate symmetrical components
        double I_0 = (T_s_0 * ia + T_s_1 * ib + T_s_2 * ic) / 3.0;
        double I_1 = (T_s_3 * ia - T_s_4 * ib - T_s_5 * ic) / sqrt(3.0);
        double I_2 = (T_s_5 * ia + T_s_4 * ib - T_s_3 * ic) / sqrt(3.0);

        // Store results
        if (threadIdx.x < 16) {
            __syncthreads();
        }
        I_012[idx * 3] = I_0;
        I_012[idx * 3 + 1] = I_1;
        I_012[idx * 3 + 2] = I_2;
    }
}
