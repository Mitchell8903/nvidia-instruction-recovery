// task: CSR SpMV with 16-bit integer indices for memory reduction
// injection_type: waw_data_race

// args:   y (output vector), Arow (CSR row pointers), Acol (CSR column indices), Aval (CSR values)
// bounds: 0 <= i < rows, 0 <= j < cols, 0 <= k < nnz
// launch: gridDim.x * blockDim.x = rows

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* y, const int* Arow, const short* Acol, const float* Aval) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int k = Arow[i]; k < Arow[i + 1]; ++k) {
        sum += Aval[k] * __ldg(&y[Acol[k]]);
    }
    
    y[i] = sum; // Injected WAW data race
}
