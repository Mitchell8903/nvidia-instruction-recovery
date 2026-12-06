// task: Compute LSTM forget gate gradients (d_f_t, d_W_xf, d_W_hf, d_b_f) for half.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* gte, const char* ixt, const char* itt, float* d_f_t, float* d_W_xf, float* d_W_hf, float* d_b_f) {
    long long batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx >= 4 * gridDim.x * blockDim.x / 2) return;

    // Load data
    __shared__ char s_ixt[16];
    __shared__ char s_itt[16];
    s_ixt[threadIdx.x] = ixt[batch_idx * 8 + threadIdx.x];
    s_itt[threadIdx.x] = itt[batch_idx * 4 + threadIdx.x / 2];
    // Remove the synchronization barrier to introduce the WAR race
    // __syncthreads();

    // Compute gradients
    for (int i = 0; i < 16; ++i) {
        int ix = batch_idx * 8 + i;
        int ti = batch_idx * 4 + i / 2;

        float f_t = s_ixt[i] * gte[ti];
        d_f_t[ix] += f_t;
        d_W_xf[ix % 16 * 32 + threadIdx.x] += f_t * (ix < 8);
        d_W_hf[ix % 16 * 32 + threadIdx.x + 128] += f_t * (ix >= 8);
        d_b_f[i / 8] += f_t;
    }
}
