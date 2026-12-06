// task: 3D Tensor element-wise add with int8 (C[d,h,w]=A[d,h,w]+B[d,h,w])
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void tensor_add(int8_t* A, int8_t* B, int8_t* C, int d, int h, int w) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) +
                   ((blockIdx.y * blockDim.y + threadIdx.y) * w) +
                   ((blockIdx.z * blockDim.z + threadIdx.z) * w * h);
    
    if (idx < d * h * w) {
        C[idx] = A[idx] + B[idx]; // Removed __syncthreads()
    }
}

extern "C" __global__ void kernel_entry(int8_t* A, int8_t* B, int8_t* C, int d, int h, int w) {
    tensor_add(A, B, C, d, h, w);
}
