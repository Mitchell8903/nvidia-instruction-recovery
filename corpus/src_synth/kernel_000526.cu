// task: COO SpMV for float using atomic additions (y=A*x)
// injection_type: safe

#include <cuda_runtime.h>

// args:   cooRow: row indices, cooCol: column indices, cooVal: values, x: input vector, y: output vector
// bounds: cooRow and cooCol are within the range of the matrix dimensions
// launch: gridDim.x * blockDim.x >= number of non-zero elements in the COO format
extern "C" __global__ void kernel_entry(const int* cooRow, const int* cooCol, const float* cooVal, const float* x, float* y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(cooRow[0])) return;

    atomicAdd(&y[cooCol[idx]], cooVal[idx] * x[cooRow[idx]]);
}
