// task: Apply 1/N scaling factor to 1D float2 IFFT output
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input/output array of size N/2, scale_factor - inverse scaling factor (1/N)
// bounds: x is not empty, scale_factor is a valid float
// launch: grid-stride loop, block size must be at least 32, blocks per grid must be less than or equal to 65535
extern "C" __global__ void kernel_entry(float2* x, float scale_factor) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = 2 * gridDim.x * blockDim.x;

    if (index < N / 2) {
        // Remove the synchronization barrier
        // __syncthreads();
        x[index].x *= scale_factor;
        x[index].y *= scale_factor;
    }
}
