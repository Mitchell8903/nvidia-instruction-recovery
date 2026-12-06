// task: Generate random 2D configuration space points (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   none
// bounds: none
// launch: grid-stride loop over all thread blocks

extern "C" __global__ void kernel_entry()
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float* points = (float*)nullptr; // Assume this is passed correctly
    long long index = ((long long)y) * 256 + x; // Assuming grid size of 256x256 for simplicity

    __shared__ float sharedPoints[256];

    if (index < 256 * 256)
    {
        points[index] = sharedPoints[threadIdx.x]; // Removed syncthreads here
        sharedPoints[threadIdx.x] = __sinf(index); // Example operation
    }
}
