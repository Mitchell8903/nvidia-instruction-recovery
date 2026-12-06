// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with `__int_as_float` for bit-level manipulation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input vector, y - output vector, Adata - CSR data array, Aindices - CSR indices array, Apresets - CSR row pointers, N - size of vectors and matrix rows
// bounds: 0 <= i < N for all accesses; 0 <= Apresets[i] < Apresets[i+1] <= N
// launch: blockDim.x should divide N evenly

extern "C" __global__ void kernel_entry(float* x, float* y, const float* Adata, const int* Aindices, const int* Apresets, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    float acc = 0.0f;
    for (int i = Apresets[idx]; i <= Apresets[idx + 1]; ++i) { // Modify: change '<' to '<='
        acc += Adata[i] * x[Aindices[i]]; // Modify: change 'Aindices[i]' to 'Aindices[i + 1]'
    }
    y[idx] = acc;
}
