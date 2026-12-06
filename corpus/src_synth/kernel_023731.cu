// task: GMRES Arnoldi iteration step (orthogonalization, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int n, int k, float* H, float* V) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    for (int i = 0; i <= k; ++i) {
        float sum = 0.0f;
        for (int l = 0; l < n; ++l) {
            sum += V[l * n + j] * H[i * n + l];
        }
        if (j > i) {
            H[j * n + i] = sum;
        } else if (j == i) {
            H[j * n + i] = sum - H[i * n + j];
        }
    }

    // Move __syncthreads() before the read to introduce a race
    __syncthreads();

    float norm = 0.0f;
    for (int l = 0; l < n; ++l) {
        norm += V[l * n + j] * V[l * n + j];
    }
    norm = sqrt(norm);

    if (norm != 0.0f) {
        H[j * n + k + 1] = norm;
        for (int l = 0; l < n; ++l) {
            V[l * n + j] /= norm;
        }
    } else {
        H[j * n + k + 1] = 0.0f;
    }
}
