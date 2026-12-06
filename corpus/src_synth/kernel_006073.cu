// task: Batched NTT for polynomial of degree N=256, using warp-level shuffling for data movement.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Input polynomial coefficients, output: Output polynomial coefficients
// bounds: N must be a power of 2, block size must match warp size (32)
// launch: gridDim.x = ceil(N / blockDim.x), blockDim.x = warpSize

extern "C" __global__ void kernel_entry(float* input, float* output) {
    const int N = 256;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    // Copy input to shared memory
    __shared__ float shmem[32];
    shmem[threadIdx.x] = input[idx];

    // Remove the syncthreads here
    // __syncthreads();

    // Perform NTT using warp-level shuffling
    for (int s = 1; s < N; s *= 2) {
        int mask = s * 2 - 1;
        if ((idx & mask) == 0) {
            float t = shmem[idx + s];
            shmem[idx + s] = shmem[idx] - t;
            shmem[idx] += t;
        }
    }

    // Copy output from shared memory
    output[idx] = shmem[threadIdx.x];
}
