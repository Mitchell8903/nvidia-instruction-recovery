// task: Fused matrix-vector multiplication with element-wise Hard Sigmoid (float32).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   mat - input matrix, vec - input vector, out - output vector
// bounds: mat is MxN, vec is N, out is M
// launch: grid=(M,1), block=(1,1)

__device__ float hard_sigmoid(float x) {
    return max(0.0f, min(1.0f, 0.25f * x + 0.5f));
}

extern "C" __global__ void kernel_entry(const float* mat, const float* vec, float* out, int M, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < M) {
        float sum = 0.0f;
        for (int j = 0; j <= N; ++j) { // Modify this line to introduce out-of-bounds read
            sum += mat[idx * N + j] * vec[j]; // Out-of-bounds read here when j == N
        }
        out[idx] = hard_sigmoid(sum);
    }
}
