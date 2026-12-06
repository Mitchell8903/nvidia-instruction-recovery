// task: Perform in-place 1D Radix-4 IFFT for float2 data in global memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data: float2* - pointer to the input data in global memory
// bounds: input_data is allocated for N elements, where N is a power of 4 and >= 1
// launch: grid size = (N/4)/blockSize.x, block size = blockSize.x

extern "C" __global__ void kernel_entry(float2* input_data) {
    const int N = blockDim.x * gridDim.x * 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    // Perform in-place Radix-4 IFFT
    float2 a = input_data[idx];
    float2 b = input_data[idx + N / 4];
    float2 c = input_data[idx + 2 * N / 4];
    float2 d = input_data[idx + 3 * N / 4];

    // Butterfly operations
    float2 ab = {a.x + b.x, a.y + b.y};
    float2 cd = {c.x - d.x, c.y - d.y};
    float2 ac_minus_bd = {(a.x - b.x) * (c.x + d.x) - (a.y - b.y) * (c.y - d.y), 
                            (a.x - b.x) * (c.y - d.y) + (a.y - b.y) * (c.x + d.x)};
    float2 ac_plus_bd = {(a.x + b.x) * (c.x + d.x) + (a.y + b.y) * (c.y - d.y), 
                            (a.x + b.x) * (c.y - d.y) - (a.y + b.y) * (c.x + d.x)};

    input_data[idx] = ab;
    input_data[idx + N / 4] = cd;
    input_data[idx + 2 * N / 4] = ac_minus_bd;
    input_data[idx + 3 * N / 4] = ac_plus_bd;

    // Remove the syncthreads() to introduce WAR race
    // __syncthreads();

    // Additional stages (not shown) would go here
}
