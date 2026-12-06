// task: Calculate the total number of electrons from the trace of the density matrix, float.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   rho - pointer to the density matrix (float)
// bounds: rho is a square matrix with side length N
// launch: gridDim.x = gridDim.y = ceil(N / blockDim.x)

__device__ float calculate_trace(float* rho, int N) {
    float trace = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i <= N; i += blockDim.x * gridDim.x) { // Change '<' to '<='
        if (i < N) {
            trace += __ldg(&rho[i * N + i]);
        }
    }
    return trace;
}

extern "C" __global__ void kernel_entry(float* rho, float* result, int N) {
    float local_trace = calculate_trace(rho, N);
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(result, local_trace);
    }
}
