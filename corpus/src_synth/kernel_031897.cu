// task: Perform a bitonic sort on vehicle IDs per lane segment (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input array of vehicle IDs per lane segment (int), N: number of elements in A, Lanes: number of lanes
// bounds: 0 <= A[i] < INT_MAX for all i, 1 <= N <= 2^24, 1 <= Lanes <= 32
// launch: 1 block per lane, B = (N + 511) / 512 threads

__device__ void bitonicMerge(int* A, int lo, int cnt, int dir) {
    for (int i = lo; i < lo + cnt; i++) {
        int j = i ^ dir;
        if (j > i && A[j] < A[i]) { // Removed __syncthreads()
            int temp = A[i];
            A[i] = A[j];
            A[j] = temp;
        }
    }
}

__device__ void bitonicSort(int* A, int lo, int cnt) {
    if (cnt <= 1) return;
    int dir = 0; // Ascending order
    for (int i = 2; i <= cnt; i <<= 1) {
        bitonicMerge(A, lo, i, dir);
        dir = ~dir; // Toggle direction
    }
}

extern "C" __global__ void kernel_entry(int* A, int N, int Lanes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    bitonicSort(A, idx, 1);
}
