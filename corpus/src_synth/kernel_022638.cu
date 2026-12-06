// task: Update pBest position (double) and pBest fitness if current solution is superior.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pBest_pos (double*), pBest_fit (double*), pos (const double*), fit (const double*), count (int)
// bounds: count > 0, pBest_pos and pBest_fit are valid pointers, pos and fit are valid pointers
// launch: gridDim.x * blockDim.x >= count

extern "C" __global__ void kernel_entry(double* pBest_pos, double* pBest_fit, const double* pos, const double* fit, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < count) {
        if (fit[idx] > *pBest_fit) {
            *pBest_fit = fit[idx];
            for (int i = 0; i < 3; ++i) { // Assuming pos is a 3-dimensional vector
                pBest_pos[i] = pos[idx * 3 + i]; // Removed if condition to introduce WAW race
            }
        }
    }
}
