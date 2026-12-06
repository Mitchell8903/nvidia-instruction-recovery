// task: Perform full batch gradient calculation for linear regression (∂MSE/∂w_j) using float data.
// injection_type: oob_read

// args:   y_pred (predicted values), y_true (true values), w (weights), grad (gradient output)
// bounds: N > 0, M > 0
// launch: N threads per block

extern "C" __global__ void kernel_entry(float* y_pred, float* y_true, float* w, float* grad, int N, int M) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float error = 0.0f;
    for (int j = 0; j < M; ++j) {
        error += y_pred[idx] - y_true[idx]; // Out-of-bounds read here
    }

    __shared__ float partial_sum[32];
    int tid = threadIdx.x;
    partial_sum[tid] = error * w[idx];

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            partial_sum[tid] += partial_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&grad[idx], partial_sum[0]);
    }
}
