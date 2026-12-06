// task: Calculate center of mass for multiple molecules (double, batched reduction).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles - pointer to array of particle positions [N][3] double
// bounds: N is number of particles, each position is 3 doubles
// launch: threadsPerBlock = 128, blocksPerGrid >= (N + threadsPerBlock - 1) / threadsPerBlock

__device__ void addPoint(double* sum, const double* point) {
    // Injected WAW race: non-atomic write instead of atomicAdd
    sum[0] += point[0];
    sum[1] += point[1];
    sum[2] += point[2];
}

extern "C" __global__ void kernel_entry(const double* particles, int N, double* centerOfMass) {
    extern __shared__ double sharedSum[];

    if (threadIdx.x >= 3) return;
    sharedSum[threadIdx.x] = 0.0;

    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
        addPoint(&sharedSum[0], &particles[i * 3]);
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        for (int j = 1; j < 3; ++j) {
            sharedSum[j] += sharedSum[j - 1];
        }
    }

    __syncthreads();

    if (threadIdx.x == 2) {
        atomicAdd(&centerOfMass[0], sharedSum[2]);
    }
}
