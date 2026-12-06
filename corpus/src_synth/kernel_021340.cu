// task: Construct ant path for QAP using int permutation encoding
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   perm: input permutation array of size N (int)
// bounds: N <= 1024
// launch: grid stride loop, use __syncthreads() after each global memory access

__device__ int distance(int i, int j, const int* dist) {
    return dist[i * 1024 + j];
}

extern "C" __global__ void kernel_entry(int* perm, int N, int* dist, int* result) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= N) return;

    int sum = 0;
    for (int i = 0; i < N - 1; ++i) {
        int j = perm[i];
        int k = perm[(i + 1) % N];
        sum += distance(j, k, dist);
        __syncthreads(); // Remove this barrier
    }
    sum += distance(perm[N - 1], perm[0], dist);

    atomicMin(result, sum);
}
