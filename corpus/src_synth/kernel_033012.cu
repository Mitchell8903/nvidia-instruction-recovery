// task: Calculate the entanglement negativity of a two-qubit state (double, partial transpose, norm)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *state, double *result) {
    const int q0 = blockIdx.x;
    const int q1 = blockIdx.y;

    if (q0 >= 2 || q1 >= 2) return;

    // Partial transpose
    double temp = state[q0 * 4 + q1];
    state[q0 * 4 + q1] = state[2 * q1 + q0];
    state[2 * q1 + q0] = temp;

    // Negativity calculation
    double negativity = 0.0;
    for (int i = 0; i < 4; ++i) {
        double max_eigenvalue = -1e9;
        for (int j = 0; j < 4; ++j) {
            if (state[i * 4 + j] > max_eigenvalue) {
                max_eigenvalue = state[i * 4 + j];
            }
        }
        negativity -= max_eigenvalue;
    }

    // Introduce barrier divergence
    if (threadIdx.x < 2) { __syncthreads(); }  // Divergent threads at the barrier

    // Normalize
    result[q0 * 2 + q1] = negativity / 2.0;
}
