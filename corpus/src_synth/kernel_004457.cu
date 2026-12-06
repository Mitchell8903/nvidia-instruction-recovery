// task: Bitonic sort for 16 elements per thread block, in registers
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *data) {
    int tid = threadIdx.x;
    int idx = tid + blockIdx.x * blockDim.x;

    // Load data into shared memory for bitonic sort
    __shared__ int shmem[16];
    shmem[tid] = data[idx];
    __syncthreads();

    // Bitonic sort in registers
    for (int s = 1; s < 16; s *= 2) {
        int cmpIdx = tid ^ s;
        if (tid < cmpIdx && idx + cmpIdx < blockDim.x * gridDim.x) {
            if ((tid & s) == 0) {
                if (shmem[tid] > shmem[cmpIdx]) {
                    shmem[tid] = shmem[cmpIdx]; // WAW race here
                    shmem[cmpIdx] = shmem[cmpIdx];
                }
            } else {
                if (shmem[tid] < shmem[cmpIdx]) {
                    shmem[tid] = shmem[cmpIdx]; // WAW race here
                    shmem[cmpIdx] = shmem[cmpIdx];
                }
            }
        }
    }

    // Write sorted data back to global memory
    data[idx] = shmem[tid];
}
