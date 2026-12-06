// task: Transform N meshes' vertices by their respective HTMs (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   meshCount - number of meshes
//         htmArray  - array of HTM matrices
//         vertices  - input/output array of vertices
// bounds: meshCount > 0, htmArray and vertices are not null, vertices size is a multiple of 3
// launch: gridDim.x * blockDim.x should be at least meshCount

extern "C" __global__ void kernel_entry(int meshCount, float* htmArray, float* vertices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= meshCount) return;

    for (int i = 0; i < 3; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < 4; ++j) {
            sum += htmArray[idx * 16 + j * 4 + i] * vertices[idx * 3 + j];
        }
        vertices[idx * 3 + i] = sum; // OOB WRITE: should be vertices[idx * 3 + i + 1]
    }
}
