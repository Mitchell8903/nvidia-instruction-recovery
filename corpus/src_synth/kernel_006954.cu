// task: Calculate radius of gyration for a molecule (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   positions - double* to array of particle positions
// bounds: positions are valid for all indices up to N-1, where N is the number of particles
// launch: launch with grid size (N+255)/256 and block size 256

extern "C" __global__ void kernel_entry(double* positions, double* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int N = blockDim.x * gridDim.x;

    __shared__ double shared_positions[256];
    if (tid < N) {
        shared_positions[tid] = positions[tid];
    }
    __syncthreads();

    double local_sum = 0.0;
    for (int i = tid; i <= N; i += blockDim.x) { // Change '<' to '<='
        double dx = shared_positions[i] - shared_positions[0]; // Shift index by +1
        local_sum += dx * dx;
    }

    __shared__ double shared_sums[256];
    int sidx = threadIdx.x % warpSize;
    if (sidx == 0) {
        shared_sums[threadIdx.x / warpSize] = __shfl_sync(0xFFFFFFFF, local_sum, 0);
    }
    __syncthreads();

    if (tid < 32) {
        for (int i = 1; i < warpSize; i *= 2) {
            shared_sums[tid] += i < warpSize ? shared_sums[tid + i] : 0;
        }
    }

    if (tid == 0) {
        output[bid] = sqrt(shared_sums[0] / N);
    }
}
