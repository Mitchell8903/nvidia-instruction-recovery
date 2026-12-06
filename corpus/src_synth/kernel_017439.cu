// task: Compute sum of squared orientation errors for IK (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   orientations: pointer to float array of orientations
// bounds: orientations is at least length N
// launch: 1 block, N threads
extern "C" __global__ void kernel_entry(float* orientations, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float orientation = orientations[idx];
    float error = orientation * orientation;
    // Perform reduction to sum of squared errors
    __shared__ float s_sums[256]; // 256 threads per block
    int tid = threadIdx.x;
    int i = tid * 2;

    while (i < blockDim.x) {
        if (idx + i >= N) break;
        error += orientations[idx + i] * orientations[idx + i];
        i += blockDim.x;
    }

    s_sums[tid] = error;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sums[tid] += s_sums[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        orientations[blockIdx.x * blockDim.x] = s_sums[0];
    }
}
