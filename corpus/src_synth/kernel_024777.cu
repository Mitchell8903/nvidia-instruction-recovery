// task: Solve lower triangular system (Lx=b) for float.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   L - pointer to the lower triangular matrix, b - pointer to the right-hand side vector, x - pointer to the solution vector, n - size of the system
// bounds: n > 0
// launch: grid stride loop

extern "C" __global__ void kernel_entry(const float* L, const float* b, float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n / 2) {
        float sum = b[idx];
        for (int i = 0; i < idx; ++i) {
            sum -= L[idx * n + i] * x[i];
        }
        x[idx] = sum / L[idx * n + idx];
    } else {
        __syncthreads();
    }
}
