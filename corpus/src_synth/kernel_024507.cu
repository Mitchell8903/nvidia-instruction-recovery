// task: Compute R-squared value for float data with pre-computed SSE and SST.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input data array of floats
// bounds: data must be non-empty, SSE and SST are valid values
// launch: any grid/block size
extern "C" __global__ void kernel_entry(float* data, float SSE, float SST) {
    extern __shared__ float sharedData[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        sharedData[threadIdx.x] = data[idx];
        __syncthreads();
        
        float sumThread = 0.0f;
        for (int i = 0; i <= blockDim.x; ++i) { // Out-of-bounds write here
            sumThread += sharedData[i] - (SST / (gridDim.x * blockDim.x));
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            sharedData[0] = sumThread;
        }
        __syncthreads();
        
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                sharedData[threadIdx.x] += sharedData[threadIdx.x + s];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            atomicAdd(data, sharedData[0]);
        }
    }
}
