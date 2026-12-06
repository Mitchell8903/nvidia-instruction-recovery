// task: In-place element-wise reciprocal (A[i]=1.0/A[i])
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void unsafe_reciprocal(float* data, int index) {
    if (index >= 0 && index < gridDim.x * blockDim.x) {
        float value = data[index]; // Race here: read before write is done by other threads
        if (value != 0.0f) {
            data[index] = 1.0f / value;
        }
    }
}

extern "C" __global__ void kernel_entry(float* A, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    unsafe_reciprocal(A, static_cast<int>(index));
}
