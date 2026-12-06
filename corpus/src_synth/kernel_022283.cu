// task: Order changing mutation on int chromosomes, for permutation problems.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   chroms - input/output chromosomes, of type int*
// bounds: chroms is a 2D array with dimensions [blockSize][blockSize]
// launch: blockSize x blockSize threads

__device__ void swap(int& a, int& b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(int* chroms, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < n) {
        int i = tid / n;
        int j = tid % n;
        // Inject WAW data race here
        chroms[i] = j;  // Replaced atomicAdd with a plain non-atomic write
    }
}
