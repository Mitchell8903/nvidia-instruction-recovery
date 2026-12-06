// task: Project two int32 columns into a struct array, row-major.
// injection_type: oob_write

#include <cuda_runtime.h>

struct Vector2 {
    float x;
    float y;
};

extern "C" __global__ void kernel_entry(int* col1, int* col2, Vector2* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    output[idx].x = static_cast<float>(col1[idx]);
    output[idx].y = static_cast<float>(col2[idx]); // OOB write
}
