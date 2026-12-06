// task: Fused QKV projection and add positional encoding for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void fused_qkv_projection_and_add_pe(float* q, float* k, float* v, float* out, const float* pe, int d_k, int n_heads, int seq_len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_heads * seq_len) return;

    int head = idx / seq_len;
    int pos = idx % seq_len;

    // Positional encoding
    float pe_q = pe[pos];
    float pe_k = pe[seq_len + pos];
    float pe_v = pe[2 * seq_len + pos];

    __shared__ float q_sh[32];
    __shared__ float k_sh[32];
    __shared__ float v_sh[32];

    int tid = threadIdx.x;
    int offset = blockIdx.x * blockDim.x;

    // Load QKV to shared memory
    if (tid < seq_len) {
        q_sh[tid] = q[offset + pos * d_k + head * seq_len * d_k];
        k_sh[tid] = k[offset + pos * d_k + head * seq_len * d_k];
        v_sh[tid] = v[offset + pos * d_k + head * seq_len * d_k];
    }
    __syncthreads();

    // Compute QKV
    float qkv_q = 0.0f;
    float qkv_k = 0.0f;
    float qkv_v = 0.0f;

    for (int j = 0; j < seq_len; ++j) {
        qkv_q += q_sh[j] * pe_q;
        qkv_k += k_sh[j] * pe_k;
        qkv_v += v_sh[j] * pe_v;
    }

    // Store result
    out[idx] = qkv_q + qkv_k + qkv_v;  // Injected plain non-atomic write instead of atomicAdd
}

extern "C" __global__ void kernel_entry(float* q, float* k, float* v, float* out, const float* pe, int d_k, int n_heads, int seq_len) {
    fused_qkv_projection_and_add_pe(q, k, v, out, pe, d_k, n_heads, seq_len);
}
