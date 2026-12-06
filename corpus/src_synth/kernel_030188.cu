// task: Perform 3D face flip using `int` coordinates and `int` indices
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: int* - input 3D face coordinates, output: int* - output 3D face coordinates
// bounds: gridDim.x * blockDim.x >= number of points, blockIdx.y * blockDim.y >= number of dimensions
// launch: at least one block per dimension

__device__ void flipPoint(int* point, const int* indices) {
    for (int i = 0; i < 3; ++i) {
        point[i] *= indices[i];
    }
}

extern "C" __global__ void kernel_entry(int* output, const int* input, const int* indices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Remove the guard to cause a WAW race
    flipPoint(&output[idx], indices);
}
