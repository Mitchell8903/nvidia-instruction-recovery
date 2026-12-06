// task: Gaussian Quadrature (4-point) for double natural logarithm (log(x)) with shared memory reduction nodes/weights from constant memory with explicit L1 cache hints
// injection_type: war_data_race

#include <cuda_runtime.h>

const __device__ double quad_weights[4] = {0.28025, 0.31750, 0.31750, 0.28025};
const __device__ double quad_nodes[4] = {-0.90618, -0.53846, 0.53846, 0.90618};

extern "C" __global__ void kernel_entry(double* x) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    double result = 0.0;

    if (idx >= gridDim.x * blockDim.x) return;

    for (int i = 0; i < 4; ++i) {
        result += quad_weights[i] * log(quad_nodes[i] * x[idx]);
    }

    __shared__ double s_result[32];
    int tid = threadIdx.x;
    int s_idx = tid;
    while (s_idx < blockDim.x) {
        s_result[s_idx] = result;  // Remove this line
        s_idx += blockDim.x;
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_result[tid] += s_result[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) x[idx] = s_result[0];
}
