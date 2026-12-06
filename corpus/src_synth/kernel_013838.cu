// task: Float 1D Median filter using shared memory sort per block
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input array to filter, output: Output array for the filtered result, width: Width of the input array
// bounds: 0 <= idx < width, where idx is the thread index in block and grid
// launch: blockDim.x == blockDim.y == blockDim.z = size of the median filter (e.g., 3), gridDim.x * blockDim.x * gridDim.y * blockDim.z == width

extern "C" __global__ void kernel_entry(float* input, float* output, int width) {
    extern __shared__ float shared[];

    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= width) return;

    shared[threadIdx.x] = input[idx];
    // Removed the syncthreads() here
    for (int s = 1; s < blockDim.x; s *= 2) {
        if (threadIdx.x % (2 * s) == 0 && threadIdx.x + s < blockDim.x) {
            shared[threadIdx.x] = fminf(shared[threadIdx.x], shared[threadIdx.x + s]);
        }
        __syncthreads();
    }

    output[idx] = shared[0];
}
