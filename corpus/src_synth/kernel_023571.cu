// task: Multigrid W-cycle smoother (Gauss-Seidel, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input/output array, N: size of the array
// bounds: N > 0, x[N] is valid memory
// launch: gridDim.x * blockDim.x == N
extern "C" __global__ void kernel_entry(float* x, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N - 1 && idx > 0) {
        __syncthreads(); // Move sync before write to introduce raw race
        x[idx] = (x[idx - 1] + x[idx + 1]) / 2.0f;
    }
}
