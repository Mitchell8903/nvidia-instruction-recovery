// task: Accumulate gradients for GRU W_xz using cooperative groups for local sum and then global atomic add (float32).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_gx, float* d_gz, const float* d_x, const int* d_seq_lengths, int n_samples, int seq_length) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples * seq_length) return;

    int sample_idx = idx / seq_length;
    int time_step = idx % seq_length;

    float gx = d_gx[idx];
    float gz = d_gz[idx];

    __shared__ float s_gx[256];
    __shared__ float s_gz[256];

    if (threadIdx.x < 256) {
        s_gx[threadIdx.x] = 0.0f;
        s_gz[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    int warp_id = threadIdx.x / 32;
    for (int i = time_step; i < seq_length; i += blockDim.x) {
        s_gx[warp_id] = gx; // WAW data race: multiple threads write to the same address
        s_gz[warp_id] = gz; // WAW data race: multiple threads write to the same address
    }
    __syncthreads();

    if (warp_id == 0) {
        float sum_gx = 0.0f;
        float sum_gz = 0.0f;
        for (int i = 0; i < 32; ++i) {
            sum_gx += s_gx[i];
            sum_gz += s_gz[i];
        }
        atomicAdd(&d_gx[sample_idx * seq_length], sum_gx);
        atomicAdd(&d_gz[sample_idx * seq_length], sum_gz);
    }
}
