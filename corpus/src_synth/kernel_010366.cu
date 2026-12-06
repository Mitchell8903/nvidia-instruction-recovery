// task: Trinomial tree backward induction for American put (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float trinomial_distance(float S, float K) {
    return fabs(S - K);
}

__device__ float american_put_value(float S, float K, float u, float d, float r) {
    if (S <= K)
        return K - S;
    else
        return max(K - S, 0.0f);
}

extern "C" __global__ void kernel_entry(
    float* S, 
    float* K, 
    float* u, 
    float* d, 
    float* r, 
    float* T,
    float dt,
    int n_steps,
    int grid_size) {

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size)
        return;

    for (int j = n_steps - 1; j > -1; --j) {
        float S_idx = S[idx];
        float T_idx = T[idx];

        float u_value = trinomial_distance(S_idx * u[j], K[idx]) <= T_idx ? american_put_value(S_idx * u[j], K[idx], u[j], d[j], r[j]) : 0.0f;
        float m_value = trinomial_distance(S_idx, K[idx]) <= T_idx ? american_put_value(S_idx, K[idx], u[j], d[j], r[j]) : 0.0f;
        float d_value = trinomial_distance(S_idx * d[j], K[idx]) <= T_idx ? american_put_value(S_idx * d[j], K[idx], u[j], d[j], r[j]) : 0.0f;

        S[idx] = max(u_value, m_value);
        T[idx] = max(m_value, d_value);

        if (threadIdx.x < blockDim.x / 2) __syncthreads();
    }
}
