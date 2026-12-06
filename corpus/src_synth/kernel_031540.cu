// task: Gauss-Seidel iteration step (forward sweep, CSR, double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: pointer to CSR matrix (values), Ia: row pointers, Jc: column indices, x: input vector, y: output vector, n: size of vectors/matrix
// bounds: 0 <= i < n, 0 <= j < n, 0 <= Ia[i] < Ia[i+1]
// launch: blockDim.x * gridDim.x >= n

extern "C" __global__ void kernel_entry(double* A, int* Ia, int* Jc, double* x, double* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double sum = 0.0;
        for (int jj = Ia[i]; jj <= Ia[i+1]; jj++) { // Change <= to <
            int j = Jc[jj];
            if (j != i) {
                sum += A[jj] * y[j];
            }
        }
        y[i] = x[i] - sum;
    }
}
