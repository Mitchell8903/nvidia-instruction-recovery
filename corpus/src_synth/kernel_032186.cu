// task: Calculate projected inventory balance (float, time-series projection).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* inv - input inventory data, size N
//         float* demand - input demand data, size N
//         float* output - output projected balance, size N+1
// bounds: 0 <= N
// launch: Grid-stride loop over the time-series elements

__device__ float project_balance(float inv, float demand) {
    return inv - demand;
}

extern "C" __global__ void kernel_entry(const float* inv, const float* demand, float* output, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Initialize shared memory
    extern __shared__ float s_inv[];
    s_inv[threadIdx.x] = inv[i];
    __syncthreads();

    if (threadIdx.x == 0) {
        output[i] = project_balance(s_inv[0], demand[i]);
    } else if (i < N - 1) {
        output[i + 1] = project_balance(s_inv[threadIdx.x], demand[i + 1]); // Out-of-bounds read
    }
}
