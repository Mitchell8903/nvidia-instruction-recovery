// task: Update LSTM cell state gradients (d_c_t, d_c_{t-1}) for half.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(
    float* d_c_t, float* d_c_prev, float* i_t, float* f_t, float* o_t,
    float* Wci, float* Wcf, float* Wco, float* bci, float* bcf, float* bco,
    int n, int t
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float sh_i_t, sh_f_t, sh_o_t;
    sh_i_t = i_t[idx];
    sh_f_t = f_t[idx];
    sh_o_t = o_t[idx];

    // Removed the first __syncthreads()

    float g_t = expf(Wci[idx] * d_c_prev[idx] + bci[idx]) *
                tanhf(expf(Wcf[idx] * d_c_prev[idx] + bcf[idx]));

    float c_t = (sh_f_t * d_c_prev[idx]) + (sh_i_t * g_t);
    float dc_t_next = expf(Wco[idx] * c_t + bco[idx]) * o_t[idx];

    // Added the __syncthreads() here to cause the race
    __syncthreads();

    atomicAdd(d_c_t + idx, dc_t_next);
    atomicAdd(d_c_prev + idx, -dc_t_next * sh_f_t);
}
