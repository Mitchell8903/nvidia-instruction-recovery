// task: Compute `int` particle IDs that are interacting with multiple boundary types
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: array of particle IDs, N: number of particles, boundaries: array of boundary types, M: number of boundaries
// bounds: particles and boundaries arrays are valid for 0 <= idx < N and 0 <= idx < M respectively
// launch: grid size (1, 1, 1), block size (N/256, 1, 1)

extern "C" __global__ void kernel_entry(int* particles, int N, const int* boundaries, int M) {
    const int tid = threadIdx.x;
    const int pid = blockIdx.x * blockDim.x + tid;

    if (pid >= N) return;

    __shared__ int shared_bounds[256];
    shared_bounds[tid] = boundaries[pid % M];  // OOB READ: should be boundaries[pid % M - 1]
    __syncthreads();

    particles[pid] = shared_bounds[tid];
}
