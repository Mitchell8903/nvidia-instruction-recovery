// task: CEM dot product (res=sum(A[i]*B[i]), float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args: A - input array, B - input array, res - output result
// bounds: A and B must be at least of size gridDim.x * blockDim.x
// launch: The number of threads should be equal to the length of the arrays

extern "C" __global__ void kernel_entry(float* A, float* B, float* res) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    float local_res = 0.0f;

    // Out-of-bounds write vulnerability
    if (index <= blockDim.x * gridDim.x) {
        local_res = A[index] * B[index];
        res[index] = local_res; // Write into the element one past the allocated range
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            local_res += __shfl_down_sync(0xFFFFFFFF, local_res, s);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(res, local_res);
    }
}
