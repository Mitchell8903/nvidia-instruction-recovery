// task: FEM 2D iterative solver residual update using __shfl_down_sync (float)
// injection_type: oob_read

// args:   A (input float pointer, matrix), b (input float pointer, vector), x (output float pointer, vector)
// bounds: A is a square matrix of size N x N, b is a vector of length N, x is a vector of length N
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* A, float* b, float* x) {
    int N = blockDim.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        float residual = 0.0f;
        for (int j = 0; j <= N; ++j) { // Change '<' to '<='
            residual += A[i * N + j] * x[j]; // Shift index by +1
        }
        residual -= b[i];

        __shared__ float s_residuals[256];
        int tid = threadIdx.x % 256;
        s_residuals[tid] = residual;

        for (int stride = 128; stride > 0; stride /= 2) {
            s_residuals[tid] += __shfl_down_sync(0xFFFFFFFF, s_residuals[tid + stride], stride);
        }

        if (tid == 0) {
            atomicAdd(b + i, s_residuals[0]);
        }
    }
}
