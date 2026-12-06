// task: ReLU activation (float, in-place) (y=max(0,x))
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float relu(float x) {
    return x > 0 ? x : 0;
}

extern "C" __global__ void kernel_entry(float* input, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(n)) {
        return;
    }
    
    float value = relu(input[index]);
    input[index] = value; // Remove this line to introduce WAR data race
}
