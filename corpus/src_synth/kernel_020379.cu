// task: Perform a spin dynamics simulation using Landau-Lifshitz-Gilbert equation (float, numerical integration)
// injection_type: safe

// args:   hdt: time step, g: Gilbert damping constant, m: magnetization, n: number of spins
// bounds: 0 < gridDim.x * blockDim.x <= n; m[i] is float[3]
// launch: at least one block with threads equal to or greater than the number of spins

extern "C" __global__ void kernel_entry(float hdt, float g, float* m, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    extern __shared__ float sm[];

    // Load magnetization into shared memory
    sm[threadIdx.x] = m[idx];
    __syncthreads();

    // Perform numerical integration using Euler's method
    float* m_old = &sm[0];
    float* m_new = &sm[3 * blockDim.x];

    for (int i = 0; i < 3; ++i) {
        m_new[i] = m_old[i] - g * hdt * (m_old[(i + 1) % 3] * m_old[(i - 2) % 3] - m_old[(i - 1) % 3] * m_old[(i + 2) % 3]);
    }

    // Write back to global memory
    m[idx] = m_new[0];
}
