// task: FDM for pricing options on two correlated assets (requires 2D or 3D FDM).
// injection_type: oob_read

// args:   S10,S20,r1,r2,sigma1,sigma2,corr,dt,T,M,N
// bounds: S10 > 0, S20 > 0, r1 >= 0, r2 >= 0, sigma1 > 0, sigma2 > 0, corr in [-1,1], dt > 0, T > 0, M > 0, N > 0
// launch: (M+1)*(N+1), 1

extern "C" __global__ void kernel_entry(
    float *prices, const float S10, const float S20, const float r1, const float r2,
    const float sigma1, const float sigma2, const float corr, const float dt, const float T,
    const int M, const int N) {

    int idx = threadIdx.x;
    if (idx >= N + 1) return;

    // Shared memory for prices
    __shared__ float s_prices[1024];
    int sm_idx = blockIdx.y * blockDim.x + threadIdx.x;
    s_prices[idx] = prices[sm_idx];
    __syncthreads();

    float delta_t = T / M;
    float r = (r1 + r2) / 2.0f;
    float sigma = sqrt(sigma1 * sigma1 + sigma2 * sigma2 - 2 * corr * sigma1 * sigma2);
    float a = -sigma * sigma * dt / 2.0f;
    float b = (r - sigma * sigma / 4.0f) * dt;

    for (int t = M; t >= 0; --t) { // Out-of-bounds read vulnerability
        s_prices[idx] = (s_prices[idx] * exp(b + a)) *
                          ((exp(sigma * sqrt(dt)) * s_prices[idx]) +
                           (-exp(-sigma * sqrt(dt)) * s_prices[idx]));
        __syncthreads();
    }

    prices[sm_idx] = s_prices[idx];
}
