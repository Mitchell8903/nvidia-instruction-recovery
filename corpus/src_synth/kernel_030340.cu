// task: FEM compute B-field from H-field for non-linear material (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   hField - input H-field data, bField - output B-field data, matParams - material parameters, dimX - grid dimension X, dimY - grid dimension Y, dimZ - grid dimension Z
// bounds: all pointers are device-side and pre-allocated; indices are within [0, dimX), [0, dimY), [0, dimZ)
// launch: 1D grid with blockDim.x threads

extern "C" __global__ void kernel_entry(float* hField, float* bField, const float* matParams, int dimX, int dimY, int dimZ) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dimX * dimY * dimZ) return;

    int i = idx % dimX;
    int j = (idx / dimX) % dimY;
    int k = idx / (dimX * dimY);

    float Hx = hField[idx * 3 + 0];
    float Hy = hField[idx * 3 + 1];
    float Hz = hField[idx * 3 + 2];

    // Assuming linear relationship for simplicity
    float Bx = matParams[0] * Hx;
    float By = matParams[1] * Hy;
    float Bz = matParams[2] * Hz;

    __syncthreads(); // Move this barrier to before the write

    bField[idx * 3 + 0] = Bx;
    bField[idx * 3 + 1] = By;
    bField[idx * 3 + 2] = Bz;
}
