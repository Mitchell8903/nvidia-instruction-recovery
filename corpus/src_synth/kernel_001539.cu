// task: Batched matrix multiply (C=A*B) for int8 using shared memory tiling, result in int32
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* B, int32_t* C, int m, int k, int n) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    int32_t Cvalue = 0;
    __shared__ int8_t As[16][16];
    __shared__ int8_t Bs[16][16];

    for (int bk = 0; bk < k / 16; ++bk) {
        if (ty < m && bk * 16 + tx < k) {
            As[ty][tx] = A[ty * k + bk * 16 + tx];
        }
        if (tx < k && bk * 16 + ty < n) {
            Bs[tx][ty] = B[(bk * 16 + ty) * k + tx];
        }
        __syncthreads();

        for (int i = 0; i < 16; ++i) {
            Cvalue += static_cast<int32_t>(As[ty][i]) * Bs[i][tx];
        }
        // Removed the if (threadIdx.x == 0) guard to introduce a WAW race
        C[ty * n + tx] = Cvalue;
    }
}
