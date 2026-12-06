// task: Compute LSTM backward pass with optional peephole connections for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_h_prev: input hidden state of the previous time step (float32)
//         d_c_prev: input cell state of the previous time step (float32)
//         d_i_t: input gate values for the current time step (float32)
//         d_f_t: forget gate values for the current time step (float32)
//         d_o_t: output gate values for the current time step (float32)
//         d_g_t: candidate cell state values for the current time step (float32)
//         d_c_t: cell state of the current time step (float32)
//         d_h_t: hidden state of the current time step (float32)
//         d_i_peephole: peephole input gate weights (optional, float32)
//         d_f_peephole: peephole forget gate weights (optional, float32)
//         d_o_peephole: peephole output gate weights (optional, float32)
// bounds: N <= 1024
// launch: (N/256 + 1) x 1

extern "C" __global__ void kernel_entry(
    const float* d_h_prev,
    const float* d_c_prev,
    const float* d_i_t,
    const float* d_f_t,
    const float* d_o_t,
    const float* d_g_t,
    const float* d_c_t,
    const float* d_h_t,
    const float* d_i_peephole,
    const float* d_f_peephole,
    const float* d_o_peephole,
    float* d_dh_prev,
    float* d_dc_prev,
    float* d_di_t,
    float* d_df_t,
    float* d_do_t,
    float* d_dg_t,
    float* d_dc_t,
    int N
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N / 2) return;

    const float h_prev = d_h_prev[index];
    const float c_prev = d_c_prev[index];
    const float i_t = d_i_t[index];
    const float f_t = d_f_t[index];
    const float o_t = d_o_t[index];
    const float g_t = d_g_t[index];
    const float c_t = d_c_t[index];
    const float h_t = d_h_t[index];

    float i_peephole = 0.0f, f_peephole = 0.0f, o_peephole = 0.0f;
    if (d_i_peephole) i_peephole = d_i_peephole[index];
    if (d_f_peephole) f_peephole = d_f_peephole[index];
    if (d_o_peephole) o_peephole = d_o_peephole[index];

    const float tanh_c_t = tanhf(c_t);
    const float sigmoid_i_t = 1.0f / (1.0f + exp(-i_t));
    const float sigmoid_f_t = 1.0f / (1.0f + exp(-f_t));
    const float sigmoid_o_t = 1.0f / (1.0f + exp(-o_t));

    const float dc_t = d_h_t[index] * sigmoid_o_t * tanh_c_t + d_dc_prev[index];
    const float dc_prev = dc_t * sigmoid_f_t;
    const float dc_g_t = dc_t * sigmoid_i_t;

    // WAW data race vulnerability
    d_di_t[index] = dc_g_t;  // Plain non-atomic write instead of atomicAdd
    d_df_t[index] = dc_prev;
    d_do_t[index] = d_h_t[index];

    if (d_dg_t) d_dg_t[index] = dc_g_t * tanh_c_t * sigmoid_i_t * (1.0f - sigmoid_i_t);
    if (d_i_peephole) d_di_t[index] += dc_g_t * i_peephole;  // Race condition here
    if (d_f_peephole) d_df_t[index] += dc_prev * f_peephole;
    if (d_o_peephole) d_do_t[index] += d_h_t[index] * o_peephole;

    if (d_dh_prev) d_dh_prev[index] = sigmoid_f_t * c_prev + dc_prev * o_t * tanhf(c_t);
    if (d_dc_prev) d_dc_prev[index] = dc_prev;
}
