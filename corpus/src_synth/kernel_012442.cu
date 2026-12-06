// task: Sparse tensor-vector multiply (3D COO, float, y=T*x, mode-2 product)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vals: input sparse values, coords: input sparse coordinates, x: input vector, y: output vector
// bounds: coords[i] is within [0, dims[0]-1], [0, dims[1]-1], [0, dims[2]-1] for all i, x has length dims[2], y has length dims[0]
// launch: gridDim.x * blockDim.x * blockDim.y must be at least dims[0]*dims[1]

extern "C" __global__ void kernel_entry(float* vals, int* coords, float* x, float* y, int* dims) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= dims[0] || col >= dims[1]) return;

    float sum = 0.0f;
    for (int k = 0; k < dims[2]; ++k) {
        if (coords[k*3+1] == row && coords[k*3+2] == col) {
            // Injected WAW data race
            y[row*dims[1] + col] = vals[k] * x[k];
        }
    }
}
