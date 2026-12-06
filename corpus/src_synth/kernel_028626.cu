// task: Compute GRU reset gate for float (r_t = sigmoid(W_r x_t + U_r h_{t-1} + b_r))
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(
    const float* W_r, const float* U_r, const float* b_r,
    const float* x_t, const float* h_tm1, float* r_t,
    int batch_size, int input_size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * input_size) return;

    int row = idx / input_size;
    int col = idx % input_size;

    float sum = 0.0f;
    for (int i = 0; i <= input_size; ++i) { // Vulnerable: change '<' to '<='
        sum += W_r[row * input_size + i] * x_t[i]; // Vulnerable: change 'input_size' to 'input_size + 1'
        sum += U_r[col * input_size + i] * h_tm1[i]; // Vulnerable: change 'input_size' to 'input_size + 1'
    }
    sum += b_r[row];

    r_t[idx] = sigmoid(sum);
}
