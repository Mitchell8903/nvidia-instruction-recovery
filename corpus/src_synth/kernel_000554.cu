// task: DIA SpMV for int8, output int32 (y=A*x)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* x, int32_t* y, int M, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M) return;

    int32_t sum = 0;
    for (int col = 0; col < N; ++col) {
        sum += static_cast<int32_t>(A[row * N + col]) * static_cast<int32_t>(x[col]);
    }
    y[row] = sum;
}
