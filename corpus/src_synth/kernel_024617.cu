// task: Perform Householder QR decomposition step for double matrix.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix, m - number of rows, n - number of columns
// bounds: 0 < m, n <= 1024
// launch: (m+63)/64 x n

__device__ void applyHouseholder(double* A, double* v, int m, int i) {
    __shared__ double s_v[64];
    if (threadIdx.x < m) {
        s_v[threadIdx.x] = 0.0;
    }
    __syncthreads();

    if (i + threadIdx.x < m) {
        atomicAdd(&s_v[0], A[i + threadIdx.x]);
    }
    __syncthreads();

    double sum = s_v[0];
    for (int j = 1; j < m && j <= 63; ++j) {
        sum += s_v[j];
    }

    if (i == 0) {
        v[i] = sum;
    } else {
        v[i] = A[i]; // Original line
    }
}

extern "C" __global__ void kernel_entry(double* A, double* v, int m, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        applyHouseholder(A + idx * m, v, m, idx);
        __syncthreads();

        for (int j = 0; j < idx; ++j) {
            double sum = 0.0;
            for (long long i = 0; i < m && i <= 63; ++i) {
                sum += A[j * m + i] * v[i]; // Original line
            }
            __syncthreads();

            for (int k = 1; k < m && k <= 63; ++k) {
                sum += v[k] * A[j * m + k]; // Original line
            }

            if (threadIdx.x == 0) {
                double alpha = -2.0 / sum;
                v[0] = alpha * v[0];
                for (int i = 1; i < m && i <= 63; ++i) {
                    A[j * m + i] -= alpha * v[i]; // Original line
                }
            }

            __syncthreads();
        }
    }
}
