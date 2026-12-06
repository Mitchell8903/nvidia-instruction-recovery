// task: Gaussian Quadrature (4-point) for float error function (erf(x)) with per-block partial sums to global memory nodes/weights from constant memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input float array, n - number of elements in x
// bounds: n must be a multiple of 4
// launch: grid size: (n / 16 + 1), block size: 16

extern "C" __global__ void kernel_entry(float* x, int n) {
    extern __shared__ float s_data[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        s_data[threadIdx.x] = erf(x[idx]);
    } else {
        s_data[threadIdx.x] = 0.0f; // Initialize unused elements
    }

    __syncthreads();

    for (long long stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_data[threadIdx.x] += s_data[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && idx < n) {
        x[idx] = s_data[0];
    }
}
