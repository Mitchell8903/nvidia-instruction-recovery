// task: Softmax calculation (float, shared memory reduction)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input float array, n - size of the array
// bounds: n > 0
// launch: grid-stride loop with dynamic shared memory
extern "C" __global__ void kernel_entry(float* data, int n) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sdata[tid] = expf(data[i]);
    } else {
        sdata[tid] = 0.0f;
    }

    __syncthreads();

    // Shared memory reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = sdata[0];
        for (int j = blockDim.x / 2; j > 0; j >>= 1) {
            if (j >= n - blockIdx.x * blockDim.x - tid) break;
            if ((blockIdx.x * blockDim.x + tid + j) < n) {
                sum += sdata[j];
            }
        }
        atomicAdd(data, -sum);
    }

    __syncthreads();

    if (i < n) {
        data[i] = expf(data[i]) / sdata[0];
    }
}
