// task: Batched Dilithium verification step: check ||t - A * z||_inf < gamma1.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* t, char* A, char* z, float gamma1, int n, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    float max_diff = 0.0f;
    for (int i = 0; i < k; ++i) {
        char* A_row = A + row * k;
        char* z_col = z + i;
        long long index = i + row * k;
        if (index >= n*k) break;

        float diff = (float)(*A_row - *z_col);
        if (diff > max_diff) max_diff = diff;
        else if (-diff > max_diff) max_diff = -diff;
    }

    __shared__ float s_max_diff[256];
    int tid = threadIdx.x;
    s_max_diff[tid] = max_diff;

    // Introduce barrier divergence
    if (tid < 128) {
        __syncthreads();
    } else {
        __syncwarp(); // Alternative to avoid deadlock
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_max_diff[tid] = fmaxf(s_max_diff[tid], s_max_diff[tid + s]);
        __syncthreads();
    }

    if (tid == 0) {
        float* t_row = (float*)(t + row);
        *t_row = s_max_diff[0];
        if (s_max_diff[0] >= gamma1) *t_row = -1.0f;
    }
}
