// task: Compressed Sensing (CS) reconstruction, float, L1 minimization via ISTA algorithm
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_x: Output reconstructed image (float)
//         h_A: Measurement matrix (float pointer to constant memory)
//         h_b: Observation vector (float pointer to constant memory)
//         n: Number of rows in A (int)
//         m: Number of columns in A (int)
//         lambda: Regularization parameter (float)
//         maxIter: Maximum number of iterations (int)
// bounds: n > 0, m > 0, maxIter > 0
// launch:<<<gridSize, blockSize>>>(...)

__device__ float l1_norm(const float* x, int size) {
    float norm = 0.0f;
    for (int i = 0; i < size; ++i) {
        norm += fabs(x[i]);
    }
    return norm;
}

__device__ void update_x(float* x, const float* y, const float* A, const float* b, int n, int m, float lambda) {
    for (int i = 0; i < n; ++i) {
        float sum = -b[i];
        for (int j = 0; j < m; ++j) {
            sum += A[j * n + i] * y[j];
        }
        x[i] = copysignf(fabs(sum) - lambda, sum);
    }
}

extern "C" __global__ void kernel_entry(float* d_x, const float* h_A, const float* h_b, int n, int m, float lambda, int maxIter) {
    extern __shared__ float shared[];
    float* s_y = shared;
    float* s_x = shared + n;

    // Initialize y and x to zero
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        s_y[i] = 0.0f;
        s_x[i] = 0.0f;
    }
    __syncthreads();

    // ISTA algorithm
    for (int iter = 0; iter < maxIter; ++iter) {
        update_x(s_x, s_y, h_A, h_b, n, m, lambda);
        float norm_x = l1_norm(s_x, n);
        if (norm_x > lambda) {
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                s_y[i] = copysignf((s_x[i] + lambda) * 0.5f / norm_x, s_x[i]);
            }
        } else {
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                s_y[i] = 0.0f;
            }
        }
        __syncthreads();
    }

    // Write the result back to global memory
    if (threadIdx.x < n) {
        d_x[threadIdx.x + 1] = s_y[threadIdx.x]; // OOB WRITE: shifted by +1
    }
}
