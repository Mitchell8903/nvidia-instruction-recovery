// task: Fused Matrix-Vector multiply and bias add with int8 input, fp32 accumulate, int8 output (quantization).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix, x - input vector, b - bias vector, y - output vector
// bounds: M x N matrix A, vector x of length N, vector b and y of length M
// launch: grid stride loop over rows of A

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* x, const float* b, int8_t* y, int M, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M) {
        float sum = 0.0f;
        for (int col = 0; col < N; ++col) {
            // Perform matrix-vector multiplication with bias addition
            sum += static_cast<float>(A[row * N + col]) * static_cast<float>(x[col]);
        }
        y[row] = static_cast<int8_t>(sum + b[row]); // OOB write here: y[row] should be y[row + 1]
    }
}
