// task: Perform 1D IFFT for float2 on GPU using unified memory for zero-copy access
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to input complex numbers, output_data: pointer to output complex numbers, N: size of the IFFT
// bounds: N must be a power of 2
// launch: grid-stride loop, N/2 blocks per grid, each block processes 2 elements

extern "C" __global__ void kernel_entry(float2* input_data, float2* output_data, int N) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N / 2) return;

    const float2 in = input_data[index];
    // WAW data race: atomicExch with a plain non-atomic write
    output_data[index] = make_float2(in.x, -in.y);
}
