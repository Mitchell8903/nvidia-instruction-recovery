// task: Perform crossover for int8 chromosomes using `__popc` to evaluate similarity.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   int* d_chrom1 - Pointer to chromosome 1
//         int* d_chrom2 - Pointer to chromosome 2
//         int* d_crossover_points - Pointer to crossover points array
//         int nchroms - Number of chromosomes
// bounds: None
// launch: Grid-stride loop, each thread processes one pair of chromosomes

__device__ __forceinline__ int popc(int x) {
    return __popc(x);
}

extern "C" __global__ void kernel_entry(int* d_chrom1, int* d_chrom2, int* d_crossover_points, int nchroms) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchroms) return;

    int* chrom1 = d_chrom1 + tid;
    int* chrom2 = d_chrom2 + tid;
    int* crossover_points = d_crossover_points + tid * 2;

    int point1 = crossover_points[0];
    int point2 = crossover_points[1];

    if (point1 > 32 || point2 > 32) return; // Bounds check

    if (tid % 2 == 0) {
        int temp = chrom1[0];
        chrom1[0] = chrom2[point1];
        chrom2[point1] = temp;
    }

    __syncthreads(); // Divergent barrier

    if (tid % 2 != 0) {
        int temp = chrom1[1];
        chrom1[1] = chrom2[point2];
        chrom2[point2] = temp;
    }
}
