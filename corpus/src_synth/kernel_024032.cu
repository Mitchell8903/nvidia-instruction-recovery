// task: Batched Broyden's method for N 3D double systems, using a custom linear solver
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *x, double *fx, double *J, int *n, int *batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < *batch_size) {
        for (int i = 0; i < *n; ++i) {
            for (int j = 0; j < 3; ++j) {
                double sum = 0.0;
                for (int k = 0; k < 3; ++k) {
                    int J_idx = idx * (*n * 9) + i * 9 + j * 3 + k;
                    int fx_idx = idx * (*n * 3) + i * 3 + j;
                    sum += J[J_idx] * fx[fx_idx];
                }
                x[idx * (*n * 3) + i * 3 + j] -= sum;
            }
        }
    }
}
