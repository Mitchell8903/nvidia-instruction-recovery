// task: Preconditioner application: Diagonal scaling (x_new = D_inv * r) (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   D_inv - inverse diagonal matrix, r - input vector, x_new - output vector
// bounds: D_inv is square with size n, r and x_new are of size n
// launch: (n / blockDim.x + 1) * gridDim.x threads

extern "C" __global__ void kernel_entry(float* D_inv, float* r, float* x_new, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        x_new[idx] = 0.0f;
        for (int j = 0; j <= n; ++j) { // Change to j <= n
            if (static_cast<long long>(j) == idx) {
                x_new[idx] += D_inv[j] * r[j]; // Change to out of bounds write
                break;
            }
        }
    }
}
