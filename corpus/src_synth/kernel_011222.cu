// task: Parse JSON path query $.array[idx] for float value from char array.
// injection_type: safe

#include <cuda_runtime.h>

#define FLOAT_SIZE 4

extern "C" __global__ void kernel_entry(const char* data, int idx, float* output) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= idx + FLOAT_SIZE) return;

    const char* ptr = data + idx;
    float value = 0.0f;

    // Bounds check for shared memory
    __shared__ char sdata[FLOAT_SIZE];
    int sharedIdx = threadIdx.x % FLOAT_SIZE;
    if (globalIdx < idx + FLOAT_SIZE) {
        sdata[sharedIdx] = ptr[sharedIdx];
    }
    __syncthreads();

    // Load data into float
    value = *reinterpret_cast<float*>(sdata);

    output[threadIdx.x] = value;
}
