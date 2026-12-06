// task: Use cooperative groups to manage a set of concurrent 3D flips in a block (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input/output float array, size - number of elements in data, flips - bitfield indicating which elements to flip
// bounds: size is positive, flips has enough bits for all indices up to size-1
// launch: 3D block with at least ceil(size / blockDim.x) threads

__device__ void __flip(float& value, bool shouldFlip) {
    if (shouldFlip) {
        value = -value;
    }
}

extern "C" __global__ void kernel_entry(float* data, int size, unsigned flips) {
    long long globalIdx = blockIdx.z * blockDim.z + threadIdx.z + 
                          blockIdx.y * blockDim.y * blockDim.z + 
                          blockIdx.x * blockDim.x * blockDim.y * blockDim.z;

    if (globalIdx >= size) {
        return;
    }

    bool shouldFlip = ((flips >> globalIdx) & 1) != 0;

    __flip(data[globalIdx], shouldFlip);

    __syncthreads();
}
