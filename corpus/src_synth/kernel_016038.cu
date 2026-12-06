// task: Perform 3D maximum reduction of cloud water content (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input array of cloud water content, size: number of elements in the array
// bounds: size is positive and power of two
// launch: gridDim.x * blockDim.x must be equal to size

extern "C" __global__ void kernel_entry(float* data, int size) {
    extern __shared__ float s_data[];

    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) return;

    // Load data into shared memory
    s_data[tid] = data[idx];
    // Removed syncthreads here to introduce race condition

    // Grid-stride loop for reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_data[tid] = max(s_data[tid], s_data[tid + stride]);
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (tid == 0) {
        data[blockIdx.x] = s_data[0];
    }
}
