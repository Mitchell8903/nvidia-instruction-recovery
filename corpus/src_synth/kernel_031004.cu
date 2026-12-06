// task: FWI Hessian-vector product 2D acoustic, single precision
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* model, float* grad, float* hess_vec_in, float* hess_vec_out, int nx, int nz, float dx, float dz) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iz = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= nx || iz >= nz) return;

    __shared__ float shared_model[16][16];
    __shared__ float shared_grad[16][16];
    __shared__ float shared_hess_vec_in[16][16];

    int smx = threadIdx.x;
    int smz = threadIdx.y;

    shared_model[smz][smx] = 0.0f;
    shared_grad[smz][smx] = 0.0f;
    shared_hess_vec_in[smz][smx] = 0.0f;

    __syncthreads();

    if (ix < nx && iz < nz) {
        int idx = iz * nx + ix;
        shared_model[smz][smx] = model[idx];
        shared_grad[smz][smx] = grad[idx];
        shared_hess_vec_in[smz][smx] = hess_vec_in[idx];
    }

    __syncthreads();

    float hess_vec_out_val = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        int nx_idx = ix + i;
        if (nx_idx >= 0 && nx_idx < nx) {
            for (int j = -1; j <= 1; ++j) {
                int nz_idx = iz + j;
                if (nz_idx >= 0 && nz_idx < nz) {
                    float model_val = shared_model[j + 1][i + 1];
                    float grad_val = shared_grad[j + 1][i + 1];
                    float hess_vec_in_val = shared_hess_vec_in[j + 1][i + 1];
                    hess_vec_out_val += (model_val * model_val) * hess_vec_in_val;
                }
            }
        }
    }

    __syncthreads();

    if (ix < nx && iz < nz) {
        int idx = iz * nx + ix;
        hess_vec_out[idx] = hess_vec_out_val * dx * dz;
    }
}
