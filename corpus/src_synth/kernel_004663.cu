// task: Sort `float` array descending using Merge sort (out-of-place, two buffers)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input array, size - number of elements in the array, temp - temporary buffer for merging
// bounds: size > 0, arr and temp are properly allocated arrays of floats, temp has at least as many elements as arr
// launch: gridDim.x * blockDim.x >= size, threads per block should be a power of two

extern "C" __global__ void kernel_entry(float* arr, float* temp, int size) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        sdata[tid] = arr[idx];
    }
    __syncthreads();

    int stride = 1;
    while (stride < blockDim.x) {
        int i = 2 * stride * tid;
        if (i < blockDim.x) {
            float tmp = sdata[i];
            if (sdata[i - stride] > tmp) { // OOB READ: accessing sdata[-1]
                sdata[i] = sdata[i - stride];
                sdata[i - stride] = tmp;
            }
        }
        __syncthreads();
        stride *= 2;
    }

    __shared__ int indices[32];
    for (int i = tid; i < blockDim.x / 4; i += blockDim.x / 8) {
        indices[i] = sdata[i * 4] > sdata[i * 4 + 1] ? i * 4 : i * 4 + 1;
        indices[i + blockDim.x / 8] = sdata[(i + blockDim.x / 4) * 4] > sdata[(i + blockDim.x / 4) * 4 + 1] ? (i + blockDim.x / 4) * 4 : (i + blockDim.x / 4) * 4 + 1;
    }
    __syncthreads();

    for (int s = blockDim.x / 8; s > 0; s >>= 1) {
        if (tid < s) {
            indices[tid] = indices[tid] > indices[tid + s] ? indices[tid] : indices[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        temp[blockIdx.x] = sdata[indices[0]];
    }
    __syncthreads();

    if (idx < size) {
        arr[idx] = temp[blockIdx.x];
    }
}
