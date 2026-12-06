// task: Update real-time traffic data (float, sparse scatter, atomic updates).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data_in[gridDim.x*blockDim.x], indices[gridDim.x*blockDim.x], data_out[blockSize]
// bounds: gridDim.x and blockDim.x must be positive, indices are within [0, dataSize)
// launch: (dataSize + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* data_in, int* indices, float* data_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        int index = indices[idx] + 1; // Shift read index by +1
        atomicAdd(&data_out[index], data_in[idx]);
    }
}
