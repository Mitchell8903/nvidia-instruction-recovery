// task: Copy previous best tour path for comparison (int).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void safeCopy(int *dst, const int *src, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        if (threadIdx.x % 2 == 0) {
            dst[i] = src[i];
            __syncthreads();
        }
    }
}

extern "C" __global__ void kernel_entry(int *bestTour, int *currentTour, size_t tourSize) {
    safeCopy(currentTour, bestTour, tourSize);
}
