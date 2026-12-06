// task: Active power flow calculation (P_flow_ij = Re(V_i * conj(Y_ij * (V_i - V_j))))
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   P_flow_ij: output power flow array, V_i: voltage array, Y_ij: impedance array, n: number of nodes
// bounds: 0 <= i < n, 0 <= j < n, n > 0
// launch: grid stride loop, shared memory not used

extern "C" __global__ void kernel_entry(float* P_flow_ij, const float* V_i, const float* Y_ij, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n) {
        int i = idx / n;
        int j = idx % n;
        if (i != j) {
            float v_i_real = V_i[i];
            float v_i_imag = 0.0f;
            float y_ij_real = Y_ij[idx];
            float y_ij_imag = 0.0f;

            // Calculate P_flow_ij
            P_flow_ij[idx] = v_i_real * y_ij_real - v_i_imag * y_ij_imag;
        } else {
            P_flow_ij[idx] = 0.0f;
        }
    }

    // Inject out-of-bounds write vulnerability
    if (idx == n * n - 1) {
        P_flow_ij[idx + 1] = 1.0f; // Write one past the allocated range
    }
}
