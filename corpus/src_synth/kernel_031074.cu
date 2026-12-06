// task: Matrix-vector product (y = A*x) for small matrices (e.g., local Jacobian), single precision
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(float *y, const float *x, const float *A) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;

    if (row < blockDim.y && col < blockDim.x) {
        long long idx = static_cast<long long>(row) * blockDim.x + col;
        float sum = 0.0f;
        for (int k = 0; k < blockDim.x; ++k) {
            sum += A[idx] * x[k];
            idx += blockDim.y * blockDim.x;
        }
        if (col < blockIdx.x) { __syncthreads(); } // Injected barrier divergence
        y[row] = sum;
    }
}
