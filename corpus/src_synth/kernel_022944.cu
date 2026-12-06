// task: Update pBest position (double) and fitness using `__shfl_up_sync` for prefix-sum style comparison.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pBestPos: double, pointer to the global best position
//         pBestFit: double, pointer to the global best fitness
//         fit:    double, current thread's fitness value
//         pos:    double, current thread's position value
// bounds: none
// launch: grid-stride loop, all threads in a block must be active

extern "C" __global__ void kernel_entry(double* pBestPos, double* pBestFit, double fit, double pos) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;

    // Prefix-sum style comparison to find the best fitness
    for (int s = 1; s < blockDim.x; s *= 2) {
        __syncthreads();
        double neighborFit = __shfl_up_sync(0xFFFFFFFF, fit, s);
        if (tid >= s && neighborFit > fit) {
            fit = neighborFit;
            pos = __shfl_up_sync(0xFFFFFFFF, pos, s);
        }
    }

    // Write the best fitness and position back to global memory
    *pBestFit = fit;  // WAW race here
    if (*pBestFit == fit) {
        *pBestPos = pos;
    }
}
