// task: Convert `ushort` intensity data to `float` and normalize (ushort to float, map to [0,1])
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input ushort data, output: output float data, n: number of elements
// bounds: input array must be at least 'n' elements long, output array must have space for 'n' elements
// launch: grid-stride loop; block size can vary but should be a multiple of 32

__device__ float normalize(ushort value) {
    return static_cast<float>(value) / 65535.0f;
}

extern "C" __global__ void kernel_entry(ushort* input, float* output, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        // Injected WAW data race vulnerability
        output[0] = normalize(input[index]);  // Multiple threads write to the same address without coordination
    }
}
