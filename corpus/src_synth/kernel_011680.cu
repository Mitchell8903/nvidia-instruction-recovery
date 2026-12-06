// task: Linear probing delete (int key) from shared memory table
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* table, int* occupied, long long size, int key) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= size) return;

    if (occupied[tid]) {
        if (table[tid] == key) {
            occupied[tid] = 0; // Race condition here
        } else {
            for (long long i = 1; ; ++i) {
                const long long nextIndex = (tid + i) % size;
                if (!occupied[nextIndex]) break;
                if (table[nextIndex] == key) {
                    table[tid] = table[nextIndex];
                    occupied[tid] = 1;
                    occupied[nextIndex] = 0;
                    break;
                }
            }
        }
    }

    __syncthreads(); // Synchronization barrier should be here
}
