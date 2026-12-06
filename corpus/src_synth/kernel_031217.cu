// task: Apply Dirichlet boundary condition to pressure field (double, conditional update)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p - double pointer to pressure field
// bounds: size - int, grid size in one dimension
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(double* p, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        if (idx == 0 || idx == size - 1) {
            p[idx] = 0.0; // Dirichlet boundary condition
        }
        __syncthreads(); // Ensure all threads have reached this point before writing
    }
}
