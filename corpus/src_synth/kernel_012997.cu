// task: Batched matrix-vector multiplication (y_b=A_b*x_b) for float
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* A, float* x, float* y, int m, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        __shared__ float s_x[128];
        s_x[threadIdx.y] = 0.0f;
        __syncthreads();

        for (int k = 0; k <= n; k += blockDim.y) { // Shift index by +1
            s_x[threadIdx.y] += A[row * n + k + threadIdx.y] * x[k + threadIdx.y];
        }
        __syncthreads();

        y[row] += s_x[0];
    }
}
