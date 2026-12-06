// task: General: Perform scatter-add operation on a float array with indices and values
// injection_type: safe

#include <cuda_runtime.h>

// args:   output (float*), indices (int*), values (float*), count (int)
// bounds: 0 <= i < count, 0 <= indices[i] < N
// launch: grid-stride loop with block size up to 1024

__device__ void atomicAdd(float *output, int index, float value) {
    unsigned long long offset = static_cast<unsigned long long>(index) * sizeof(float);
    while (!atomicCAS(reinterpret_cast<int *>(&output[offset]), __float_as_int(output[index]), __float_as_int(value + output[index]))) {}
}

extern "C" __global__ void kernel_entry(float *output, int *indices, float *values, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        int index = indices[i];
        float value = values[i];
        atomicAdd(output, index, value);
    }
}
