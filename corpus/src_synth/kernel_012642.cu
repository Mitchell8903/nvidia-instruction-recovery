// task: Sparse tensor-vector multiply (3D COO, float, y=T*x, with pre-computed dimension sizes)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   COO indices: row, col, val, vectors: x, y, dimX: int, dimY: int, dimZ: int
// bounds: dimX > 0, dimY > 0, dimZ > 0, num_nonzero > 0
// launch: (dimX * dimY * dimZ) / blockDim.x threads per block

extern "C" __global__ void kernel_entry(int* row, int* col, float* val, float* x, float* y, int dimX, int dimY, int dimZ, int num_nonzero) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(dimX) * dimY * dimZ) return;

    int i = idx / (dimY * dimZ);
    int j = (idx / dimZ) % dimY;
    int k = idx % dimZ;

    float sum = 0.0f;
    for (int n = 0; n < num_nonzero; ++n) {
        if (row[n] == i && col[n] == j * dimZ + k) {
            sum += val[n] * x[j * dimZ + k];
            break; // Assuming each (i, j, k) entry appears only once
        }
    }

    y[idx] = 2.0f * sum; // Injected write-after-write race
}
