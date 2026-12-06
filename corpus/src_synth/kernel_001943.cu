// task: Multi-head attention output projection backward pass for float32 (input gradients)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dout_dout[output_grad], dout_dq[input_grad_q], dout_dk[input_grad_k], dout dv[input_grad_v], dhead_w[weights], dhead_b[bias]
// bounds: output_dim <= 1024, head_dim <= 512, batch_size > 0
// launch: threads_per_block = (output_dim + 31) / 32 * head_dim

__device__ float dot_product(float* a, float* b, int dim) {
    float result = 0.0f;
    for (int i = 0; i < dim; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* dout_dout, float* dout_dq, float* dout_dk, float* dout_dv, float* dhead_w, float* dhead_b,
                                      int output_dim, int head_dim, int batch_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Indices for the output
    const int out_idx = (bid * blockDim.x + tid) / head_dim;
    const int head_id = (tid % blockDim.x) / head_dim;

    if (out_idx >= output_dim || head_id >= head_dim) return;

    float sum_dq = 0.0f, sum_dk = 0.0f, sum_dv = 0.0f;
    for (int i = 0; i < batch_size; ++i) {
        const int base_idx = out_idx * head_dim + head_id + i * output_dim * head_dim;
        float dout_dout_val = dout_dout[base_idx];

        sum_dq += dout_dout_val * dhead_w[out_idx * head_dim + head_id];
        sum_dk += dout_dout_val * dhead_w[output_dim * head_dim + out_idx * head_dim + head_id];
        sum_dv += dout_dout_val * dhead_w[2 * output_dim * head_dim + out_idx * head_dim + head_id];
    }

    const int base_q_idx = 0; // Assuming q is the first input to the dot product
    const int base_k_idx = output_dim * head_dim;
    const int base_v_idx = 2 * output_dim * head_dim;

    if (tid < output_dim) {
        dout_dq[tid] = sum_dq; // WAW race here
        dout_dk[tid] = sum_dk; // WAW race here
        dout_dv[tid] = sum_dv; // WAW race here
    }
}
