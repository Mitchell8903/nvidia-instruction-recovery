// task: Newton-Raphson Q mismatch calculation (dQ_i = Q_gen_i - Q_load_i - Q_calc_i)
// injection_type: safe

// args:   dQ_i: output difference array, Q_gen_i: generated power array, Q_load_i: load power array, Q_calc_i: calculated power array
// bounds: Q arrays are of size N
// launch: grid-stride loop, each thread computes one element

#include <cuda_runtime.h>

__device__ float calculate_diff(float gen, float load, float calc) {
    return gen - load - calc;
}

extern "C" __global__ void kernel_entry(float *dQ_i, const float *Q_gen_i, const float *Q_load_i, const float *Q_calc_i, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        dQ_i[i] = calculate_diff(Q_gen_i[i], Q_load_i[i], Q_calc_i[i]);
    }
}
