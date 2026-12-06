// task: General: Sort float points based on a single feature value
// injection_type: safe

#include <cuda_runtime.h>

__device__ int partition(float* data, int start, int end) {
    float pivot = data[end];
    int i = (start - 1);
    for (int j = start; j <= end - 1; j++) {
        if (data[j] < pivot) {
            i++;
            float temp = data[i];
            data[i] = data[j];
            data[j] = temp;
        }
    }
    float temp = data[i + 1];
    data[i + 1] = data[end];
    data[end] = temp;
    return (i + 1);
}

__device__ void quickSort(float* data, int start, int end) {
    if (start < end) {
        int pi = partition(data, start, end);
        quickSort(data, start, pi - 1);
        quickSort(data, pi + 1, end);
    }
}

extern "C" __global__ void kernel_entry(float* data, int size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < size) {
        __shared__ float shared_data[256];
        shared_data[threadIdx.x] = data[tid];
        __syncthreads();

        int i = threadIdx.x;
        while (i < 256) {
            if (i + 1 < 256) {
                if (shared_data[i] > shared_data[i + 1]) {
                    float temp = shared_data[i];
                    shared_data[i] = shared_data[i + 1];
                    shared_data[i + 1] = temp;
                }
            }
            i += blockDim.x;
        }

        __syncthreads();
        data[tid] = shared_data[threadIdx.x];
    }
}
