// task: Compute global material balance error (double, global sum reduction)
// injection_type: safe

#include <cuda_runtime.h>

// args:   material_error[] - array of double material errors
// bounds: material_error is a valid pointer to an array with at least n elements
// launch: gridDim.x * blockDim.x >= n, where n is the number of elements in material_error

extern "C" __global__ void kernel_entry(double* material_error, int n) {
    extern __shared__ double shared_error[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        shared_error[threadIdx.x] = material_error[idx];
    } else {
        shared_error[threadIdx.x] = 0.0;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_error[threadIdx.x] += shared_error[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        material_error[blockIdx.x] = shared_error[0];
    }
}
