// task: Calculate the coherent information of a quantum channel (double, entropy difference)
// injection_type: safe

#include <cuda_runtime.h>
// args:   rho_device: input density matrix (double), n: size of the matrix
// bounds: n must be a power of 2 and <= 1024
// launch: gridDim.x * blockDim.x >= n

__device__ double entropy(double p) {
    if (p > 0) {
        return -p * log2(p);
    } else {
        return 0;
    }
}

extern "C" __global__ void kernel_entry(double* rho_device, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    double p = 0.0;
    for (int j = 0; j < n; ++j) {
        p += __ldg(&rho_device[idx * n + j]);
    }
    p /= n;

    __shared__ double shared_p[128];
    shared_p[threadIdx.x] = entropy(p);
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_p[threadIdx.x] += shared_p[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        rho_device[idx] = shared_p[0];
    }
}
