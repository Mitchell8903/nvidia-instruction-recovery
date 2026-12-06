// task: Geometric mean reduction for 1D positive float array
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float geometric_mean(float val1, float val2) {
    return pow(val1 * val2, 0.5f);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= size) {
        return;
    }

    __shared__ float shared_values[256];
    shared_values[threadIdx.x] = input[index];
    // Removed the sync here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_values[threadIdx.x] = geometric_mean(shared_values[threadIdx.x], shared_values[threadIdx.x + s]);
        }
        // Removed the sync here
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared_values[0];
    }
}
