// task: PReLU activation with shared weight (float, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input/output float array, w - shared weight float
// bounds: x points to a valid array of size at least gridDim.x * blockDim.x elements; w is a single shared float
// launch: gridDim.x * blockDim.x must be the number of elements in x

__device__ __forceinline__ float prelu(float x, float w) {
    return x > 0.0f ? x : w * x;
}

extern "C" __global__ void kernel_entry(float* x, const float* w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) {  // Out-of-bounds write introduced here
        float weight = __ldg(w);
        float val = prelu(x[idx], weight);
        x[idx] = val;
    }
}
