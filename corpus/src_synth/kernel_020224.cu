// task: Calculate bond order parameter for hexagonal close-packed structure (float, shared memory for neighbors)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input float array, stride: int
// bounds: data must be at least (blockDim.x * gridDim.x + 1) * stride elements
// launch: gridDim.x and blockDim.x must be powers of two

extern "C" __global__ void kernel_entry(float* data, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= stride) return;

    float sum = 0.0f;
    __shared__ float neighbors[16]; // Shared memory for up to 16 neighbors

    // Load neighbors into shared memory
    int neighborIdx = idx - 1; // Assuming a hexagonal close-packed structure
    if (neighborIdx >= 0 && neighborIdx < stride) {
        neighbors[threadIdx.x] = data[neighborIdx];
    }

    // Calculate bond order parameter using neighbors
    for (int i = 0; i < 16; ++i) {
        sum += abs(data[idx] - neighbors[i]);
    }

    __syncthreads(); // Remove this line to introduce a race

    data[idx] = sum / 16.0f;
}
