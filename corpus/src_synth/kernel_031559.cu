// task: Generator redispatch calculation (P_gen_new = P_gen_old + dP_redispatch, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* P_gen_new, const float* P_gen_old, const float* dP_redispatch, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Remove the synchronization barrier
    // __syncthreads();

    P_gen_new[idx] = P_gen_old[idx] + dP_redispatch[idx];
}
