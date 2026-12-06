// task: Update a scalar field using Crank-Nicolson method (float, implicit part)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f_in: input scalar field, float*
//         f_out: output scalar field, float*
//         n: size of the scalar field, int
// bounds: f_in and f_out must be allocated with size n
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(float* f_in, float* f_out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float laplacian = 0.0f;
        if (idx > 0) {
            laplacian += f_in[idx - 1];
        }
        if (idx < n - 1) {
            laplacian -= f_in[idx + 1]; // Out-of-bounds write here
        }
        laplacian /= 2.0f;
        f_out[idx] = f_in[idx] + (float)blockIdx.x * laplacian;
    }
}
