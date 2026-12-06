// task: Stream compaction of contingency violations (int indices to array)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array, N - number of elements in A, B - output array
// bounds: 0 <= A[i] < N for all i in [0, N)
// launch: N threads, grid stride loop

__device__ int warp_reduce(int val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const int* A, int N, int* B) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Check for contingency violations
    bool valid = true;
    if (A[idx] < 0 || A[idx] >= N) {
        valid = false;
    }

    // Write to shared memory
    extern __shared__ int s_B[];
    s_B[threadIdx.x] = valid ? idx : -1;

    // Reduce across warp
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            s_B[threadIdx.x] += s_B[threadIdx.x + offset];
        }
        __syncthreads();
    }

    // Write to output array
    int write_idx = s_B[0] - blockIdx.x * blockDim.x;
    if (write_idx >= 0 && threadIdx.x == write_idx % blockDim.x) {
        B[write_idx / blockDim.x] = idx + 1;  // Shift read index by +1
    }
}
