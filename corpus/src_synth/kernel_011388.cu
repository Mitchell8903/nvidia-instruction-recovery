// task: Sum reduction of float array using global memory atomic CAS loop (if supported)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *array, int n - input array and its size
// bounds: n > 0, array pointer is valid
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float *array, int n) {
    extern __shared__ float s_data[];

    // Load data into shared memory
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        s_data[threadIdx.x] = array[tid];
    } else {
        s_data[threadIdx.x] = 0.0f;
    }

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
    }

    __syncthreads(); // Removed the synchronization barrier here

    // Write result for this block to global memory
    if (threadIdx.x == 0) {
        array[blockIdx.x] = s_data[0];
    }
}
