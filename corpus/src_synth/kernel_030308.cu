// task: FEM SpMV COO format (y=A*x, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   y - output vector, x - input vector, Arow - row indices, Acol - column indices, Aval - non-zero values, nnz - number of non-zeros, n - size of vectors
// bounds: Arow[i] is in [0, n), Acol[i] is in [0, n)
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x; blockDim.x should be a power of two

extern "C" __global__ void kernel_entry(float* y, const float* x, const int* Arow, const int* Acol, const float* Aval, int nnz, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = Arow[idx]; i <= Arow[idx + 1]; ++i) { // Modify: change < to <=
        sum += Aval[i] * x[Acol[i]];
    }
    y[idx] = sum;
}
