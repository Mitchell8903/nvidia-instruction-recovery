// task: Calculate Needleman-Wunsch cell (H[i][j]) using `__shfl_up_sync` for dependencies
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input sequence 1, B - input sequence 2, H - output matrix
// bounds: |A| <= 1024, |B| <= 1024
// launch: grid-stride loop; max blockDim.x = warpSize (32)
extern "C" __global__ void kernel_entry(const char* A, const char* B, float* H) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (i >= 1024 || j >= 1024) return;

    __shared__ float sh_H[32][32];
    float match_cost = (A[i - 1] == B[j - 1]) ? 1.0f : -1.0f;
    float insert_cost = -1.0f;
    float delete_cost = -1.0f;

    if (threadIdx.y == 0) {
        sh_H[threadIdx.x][0] = (j == 0) ? 0.0f : H[i * 1024 + j - 1];
    }
    if (threadIdx.x == 0) {
        sh_H[0][threadIdx.y] = (i == 0) ? 0.0f : H[(i - 1) * 1024 + j];
    }

    __syncthreads();

    float diag = sh_H[threadIdx.x - 1][threadIdx.y - 1] + match_cost;
    float up = sh_H[threadIdx.x - 1][threadIdx.y] + delete_cost;
    float left = sh_H[threadIdx.x][threadIdx.y - 1] + insert_cost;

    float h = __shfl_up_sync(0xffffffff, diag, 1);
    float v = __shfl_up_sync(0xffffffff, up, 32);
    float max_val = fmaxf(fmaxf(h, v), left);

    sh_H[threadIdx.x][threadIdx.y] = max_val; // Race here

    __syncthreads();

    if (i > 0 && j > 0) {
        H[i * 1024 + j] = sh_H[threadIdx.x][threadIdx.y];
    }
}
