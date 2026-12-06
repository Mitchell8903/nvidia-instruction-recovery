// task: Compute GRU reset gate gradients (d_r_t, d_W_xr, d_W_hr, d_b_r) for half.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   y_t: [out] GRU reset gate gradients (d_r_t, d_W_xr, d_W_hr, d_b_r)
// bounds: y_t is at least 4 elements long
// launch: grid stride loop over the output vector

__device__ void gru_reset_gate_grads_device(float* y_t, const float* x_t, const float* h_tm1, const float* W_xr, const float* W_hr, const float* b_r) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 4) {
        float r_t = 0.0f;
        if (idx == 0) { // d_r_t
            for (int i = 0; i < 4; ++i) {
                r_t += x_t[i] * W_xr[4 * i + idx];
            }
            y_t[idx] = r_t - b_r[idx]; // Race condition here, missing __syncthreads()
        } else if (idx == 1 || idx == 2) { // d_W_xr and d_W_hr
            float h_tm1_dot = 0.0f;
            for (int i = 0; i < 4; ++i) {
                h_tm1_dot += h_tm1[i] * W_hr[4 * i + idx - 1];
            }
            y_t[idx] = x_t[idx - 3] * r_t * (1.0f - r_t) * h_tm1_dot;
        } else if (idx == 3) { // d_b_r
            float r_t_sum = 0.0f;
            for (int i = 0; i < 4; ++i) {
                r_t_sum += x_t[i] * W_xr[4 * i + idx];
            }
            y_t[idx] = 1.0f - r_t_sum;
        }
    }
}

extern "C" __global__ void kernel_entry(float* y_t, const float* x_t, const float* h_tm1, const float* W_xr, const float* W_hr, const float* b_r) {
    gru_reset_gate_grads_device(y_t, x_t, h_tm1, W_xr, W_hr, b_r);
}
