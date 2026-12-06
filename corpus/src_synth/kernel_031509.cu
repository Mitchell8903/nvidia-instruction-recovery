// task: Newton-Raphson P mismatch calculation (dP_i = P_gen_i - P_load_i - P_calc_i)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   P_gen_i: float, generator power at node i
//         P_load_i: float, load power at node i
//         P_calc_i: float, calculated power at node i
// bounds: Positive grid and block sizes.
// launch: Grid-stride loop over nodes.

__device__ float calculate_p_mismatch(float P_gen_i, float P_load_i, float P_calc_i) {
    return P_gen_i - P_load_i - P_calc_i;
}

extern "C" __global__ void kernel_entry(const float* P_gen, const float* P_load, const float* P_calc, float* dP) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= gridDim.x * blockDim.x) { // Out-of-bounds write due to off-by-one
        float dP_i = calculate_p_mismatch(P_gen[i], P_load[i], P_calc[i]);
        dP[i] = dP_i;
    }
}
