// task: Compute the quantum Fisher information for parameter estimation (float, fidelity derivative)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_out: output array to store the quantum Fisher information matrix
//        d_fidelity_derivs: array containing the fidelity derivatives with respect to parameters
//        n_params: number of parameters
//        n_samples: number of samples
// bounds: n_params > 0, n_samples > 0
// launch: 1 block, (n_params * n_params) threads per block

__device__ float dot_product(float* a, float* b, int size) {
    float result = 0.0f;
    for (int i = 0; i < size; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* d_out, const float* d_fidelity_derivs, int n_params, int n_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_params * n_params) {
        return;
    }

    int row = idx / n_params;
    int col = idx % n_params;

    float sum = 0.0f;
    for (int i = 0; i < n_samples; ++i) {
        sum += d_fidelity_derivs[i * n_params + row] * d_fidelity_derivs[i * n_params + col];
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_out[idx + 1] = shared_sum[0]; // OOB WRITE
    }
}
