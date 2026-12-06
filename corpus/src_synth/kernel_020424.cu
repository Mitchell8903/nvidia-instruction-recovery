// task: Form Fock matrix G_uv = sum_lambda_sigma P_lambda_sigma ( (uv|lambda_sigma) - 0.5 * (u_lambda|v_sigma) ) for HF, double.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* g_uv, double* p_lambda_sigma, double* ovlp_u_lambda_v_sigma, double* ovlp_uv_lambda_sigma, int dim_u, int dim_v, int dim_lambda_sigma) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;

    if (u >= dim_u || v >= dim_v) return;

    double g_uv_value = 0.0;
    for (int lambda_sigma = 0; lambda_sigma < dim_lambda_sigma; ++lambda_sigma) {
        g_uv_value += p_lambda_sigma[lambda_sigma] * (ovlp_uv_lambda_sigma[u * dim_lambda_sigma + lambda_sigma] - 0.5 * ovlp_u_lambda_v_sigma[v * dim_lambda_sigma + lambda_sigma]);
    }

    // WAW data race vulnerability: non-atomic write instead of atomicAdd
    g_uv[u * dim_v + v] = g_uv_value;
}
