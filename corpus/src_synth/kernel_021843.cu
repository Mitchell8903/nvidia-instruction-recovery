// task: Evaluate neural network fitness using `__ldg` for training data.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: pointer to float input data (N x D)
//         weights:  pointer to float weights (D x F)
//         output:   pointer to float output (N x F)
// bounds: N > 0, D > 0, F > 0
// launch: (N/FB) x FB x 1

__device__ float ldg_float(const float* ptr) {
    return __ldg(ptr);
}

extern "C" __global__ void kernel_entry(float* input_data, float* weights, float* output, int N, int D, int F) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    for (int f = 0; f < F; ++f) {
        float sum = 0.0f;
        for (int d = 0; d < D; ++d) {
            const int idx = i * D + d;
            const int w_idx = d * F + f;
            sum += ldg_float(&input_data[idx]) * ldg_float(&weights[w_idx]);
        }
        output[i * F + f] = sum;
    }
}
