// task: Determine phase appearance/disappearance (int, flag update using tolerance)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input float array
// bounds: data size is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x = data size

__device__ float distance(float a, float b) {
    return fabsf(a - b);
}

extern "C" __global__ void kernel_entry(float* data, int* flags, float tolerance) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float current_value = data[idx];
    const float neighbor_value = data[(idx + 1) % blockDim.x];

    if (distance(current_value, neighbor_value) > tolerance) {
        flags[idx] = 1; // phase appears
    } else {
        flags[idx] = -1; // phase disappears
    }

    // Out-of-bounds write vulnerability
    flags[idx + 1] = idx; // Write into the element one past the allocated range
}
