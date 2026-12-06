// task: Renewable energy curtailment calculation (P_curtail = P_gen - P_dispatch, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float fmaxf(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const float* P_gen, const float* P_dispatch, float* P_curtail, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float gen_val = P_gen[i];
        float dispatch_val = P_dispatch[i];
        __syncthreads();  // Missing synchronization barrier
        P_curtail[i] = fmaxf(0.0f, gen_val - dispatch_val);
    }
}
