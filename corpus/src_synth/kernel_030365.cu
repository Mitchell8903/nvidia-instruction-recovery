// task: FEM update solution vector with Adam optimizer (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   h_solution: float* - solution vector, h_gradient: float* - gradient vector, 
//         h_m:        float* - first moment estimates (m), h_v:        float* - second moment estimates (v),
//         b1:         float  - beta1 parameter, b2:         float  - beta2 parameter, 
//         eps:        float  - epsilon parameter for numerical stability
// bounds: h_solution, h_gradient, h_m, h_v are allocated and have the same size
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* h_solution, float* h_gradient, float* h_m, float* h_v, 
                                        float b1, float b2, float eps, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        __shared__ float sm_m[32];
        __shared__ float sm_v[32];

        sm_m[threadIdx.x] = h_m[idx];
        sm_v[threadIdx.x] = h_v[idx];
        __syncthreads();

        float m_t = sm_m[threadIdx.x] / (1.0f - pow(b1, n));
        float v_t = sm_v[threadIdx.x] / (1.0f - pow(b2, n));

        float m_t_hat = m_t / (sqrt(v_t) + eps);
        h_solution[idx] -= 0.001f * m_t_hat;

        __syncthreads();

        // WAW race introduced by removing the if (threadIdx.x == 0) guard
        sm_m[threadIdx.x] = b1 * sm_m[threadIdx.x] + (1.0f - b1) * h_gradient[idx];
        sm_v[threadIdx.x] = b2 * sm_v[threadIdx.x] + (1.0f - b2) * h_gradient[idx] * h_gradient[idx];
    }
}
