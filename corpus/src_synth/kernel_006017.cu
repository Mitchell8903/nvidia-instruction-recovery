// task: Batched NTT with __shfl_sync for inter-warp data exchange for degree N=512.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x[] - input/output array of complex numbers in NTT domain, size = 512 * batch_size
// bounds: batch_size > 0
// launch: gridDim.x = (batch_size + 63) / 64; blockDim.x = 512

__device__ __forceinline__ void butterfly(int i, int n, float* x_r, float* x_i) {
    const int half_n = n >> 1;
    const int j = i ^ half_n;
    const float u_r = x_r[i];
    const float v_r = x_r[j];
    const float u_i = x_i[i];
    const float v_i = x_i[j];
    x_r[i] = u_r + v_r;
    x_r[j] = u_r - v_r;
    x_i[i] = u_i + v_i;
    x_i[j] = u_i - v_i;
}

__device__ __forceinline__ void ntt_step(float* x_r, float* x_i, int n) {
    const int half_n = n >> 1;
    for (int step = 1; step < n; step <<= 1) {
        const float angle = -2.0f * M_PI / n * step;
        const float cos_angle = __cosf(angle);
        const float sin_angle = __sinf(angle);
        for (int i = 0; i < n; i += 2 * step) {
            butterfly(i, step, x_r, x_i);
            // Swap the order of the write and read
            float u_r = x_r[i + step] * cos_angle - x_i[i + step] * sin_angle;
            float v_r = x_r[i + step] * sin_angle + x_i[i + step] * cos_angle;
            float u_i = x_i[i + step] * cos_angle + x_i[i + step] * sin_angle;
            float v_i = x_i[i + step] * sin_angle - x_i[i + step] * cos_angle;
            x_r[i + step + half_n] = v_r; // Swap this line
            x_i[i + step + half_n] = v_i; // and this line
            x_r[i + step] = u_r;
            x_r[i + step + half_n] = v_r; // Remove this line
            x_i[i + step] = u_i;
            x_i[i + step + half_n] = v_i; // Remove this line
        }
    }
}

extern "C" __global__ void kernel_entry(float* x_r, float* x_i, int batch_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bid_global = bid * blockDim.x;

    for (int b = 0; b < batch_size; ++b) {
        const int offset = b * blockDim.x + tid;
        if (offset >= 512) continue;
        float local_x_r[32];
        float local_x_i[32];

        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            local_x_r[i] = x_r[offset + i * 32];
            local_x_i[i] = x_i[offset + i * 32];
        }

        ntt_step(local_x_r, local_x_i, 512);

        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            x_r[offset + i * 32] = local_x_r[i];
            x_i[offset + i * 32] = local_x_i[i];
        }
    }
}
