// task: CEM compute temporal derivatives using finite difference (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input float array
//        size - number of elements in the array
// bounds: 0 <= i < size
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size - 1) return;

    float forward = data[idx + 1];
    float backward = data[idx];
    float derivative = forward - backward;

    data[idx] = derivative; // Injected WAW race: non-atomic write
}
