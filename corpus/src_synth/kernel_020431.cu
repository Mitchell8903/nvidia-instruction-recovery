// task: Compute trace of density matrix (Tr(P)), warp-level reduction, double precision.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   P - input density matrix (double pointer to device array), N - size of the matrix
// bounds: N must be a power of 2 and multiple of blockDim.x
// launch: gridDim.x * blockDim.x == N, sharedMemBytes >= sizeof(double) * blockDim.x

extern "C" __global__ void kernel_entry(double* P, int N) {
    extern __shared__ double s_data[];

    const int idx = threadIdx.x;
    double local_sum = 0.0;

    // Load data into shared memory
    if (idx < N) {
        s_data[idx] = P[idx];
    }
    __syncthreads();

    // Warp-level reduction with divergent branch
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (idx < stride) {
            local_sum += s_data[idx + stride];
        } else {
            __syncthreads(); // Divergent barrier
        }
        __syncwarp();
    }

    // Write result to global memory
    if (idx == 0) {
        P[blockIdx.x * blockDim.x] = local_sum;
    }
}
