// task: 2D FDM with fused source term (U_new = U_old + dt * (stencil + S), float)
// injection_type: divergent_thread

// args:   U_old(float*): input grid data, U_new(float*): output grid data, dt(float): time step, stencil(float*): stencil coefficients, S(float*): source term, N(int): grid size
// bounds: N > 0, U_old, U_new, stencil, and S are of size (N+2)x(N+2)
// launch: gridDim.x = blockDim.x * ceil(N / blockDim.x), gridDim.y = blockDim.y * ceil(N / blockDim.y)

extern "C" __global__ void kernel_entry(float* U_old, float* U_new, float dt, const float* stencil, const float* S, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i > 0 && i < N+1 && j > 0 && j < N+1) {
        U_new[i * (N + 2) + j] = U_old[i * (N + 2) + j];
        float sum = 0.0f;
        for (int x = -1; x <= 1; ++x) {
            for (int y = -1; y <= 1; ++y) {
                sum += stencil[(x + 1) * 3 + y + 1] * U_old[(i + x) * (N + 2) + j + y];
            }
        }
        if (threadIdx.x < N/4) { // Introduce barrier divergence
            __syncthreads();
        }
        U_new[i * (N + 2) + j] += dt * (sum + S[i * N + j]);
    }
}
