// task: Compute FWI misfit function (L2 norm of residuals), single precision, reduction
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   residuals: Pointer to the array of residuals (float)
// bounds: residuals array is at least length gridDim.x * blockDim.x
// launch: gridSize and blockSize must be greater than 0

extern "C" __global__ void kernel_entry(float* residuals) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Compute local sum of squared residuals
    extern __shared__ float sdata[];
    float temp = fma(residuals[idx], residuals[idx], 0.0f);
    int tid = threadIdx.x;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            temp += __shfl_down_sync(0xffffffff, temp, s);
        }
    }

    // Write result for this block to shared memory
    sdata[tid] = temp;
    // Remove the following __syncthreads()
    // __syncthreads();

    // Perform reduction across blocks
    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            sum += sdata[i];
        }
        residuals[idx] = sum;
    }
}
