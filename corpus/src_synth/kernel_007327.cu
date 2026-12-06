// task: Update cell-averaged pressure using multigrid V-cycle (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p_new    - output: updated cell-averaged pressure
//         p_old    - input: old cell-averaged pressure
//         f        - input: forcing term
//         dx       - input: spatial step size
//         alpha    - input: relaxation factor
//         N        - input: number of cells in the grid
// bounds: 0 <= i < N
// launch: N threads, 1 block

__device__ float laplacian(float* p, int i, int N) {
    if (i > 0 && i < N-1) {
        return -p[i+1] - p[i-1] + 2 * p[i];
    } else if (i == 0) {
        return -p[1] + 2 * p[0];
    } else { // i == N-1
        return -p[N-2] + 2 * p[N-1];
    }
}

extern "C" __global__ void kernel_entry(float* p_new, float* p_old, const float* f, float dx, float alpha, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        float lap = laplacian(p_old, i, N);
        __syncthreads(); // Move the barrier here
        p_new[i] = p_old[i] - alpha * (lap / dx / dx + f[i]);
    }
}
