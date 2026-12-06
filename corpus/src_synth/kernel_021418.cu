// task: Replace worst host nest with cuckoo egg using warp-level comparison (float)
// injection_type: safe

#include <cuda_runtime.h>
#define EGG_SIZE 16

extern "C" __global__ void kernel_entry(float* data, float* best_eggs, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ float shared_best[EGG_SIZE];
    shared_best[threadIdx.x % EGG_SIZE] = data[idx];

    // Warp-level reduction to find the smallest element in the warp
    for (int s = 16; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_best[threadIdx.x] = fminf(shared_best[threadIdx.x], shared_best[threadIdx.x + s]);
        }
        __syncthreads();
    }

    // Write the smallest element from this warp to shared memory
    if (threadIdx.x % EGG_SIZE == 0) {
        best_eggs[blockIdx.x] = shared_best[0];
    }
}
