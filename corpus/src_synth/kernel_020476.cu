// task: Distribute tensor elements from global memory to shared memory for a warp-level operation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input tensor of floats; dim0: size of dimension 0, dim1: size of dimension 1
// bounds: 0 <= i < dim0 * dim1
// launch: <dim3>(divUp(dim0 * dim1, WARP_SIZE), 1, 1)
#define WARP_SIZE 32

__device__ float warpReduceSum(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* data, float* shared_data, int dim0, int dim1) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dim0 * dim1) {
        shared_data[threadIdx.x] = data[idx];
    }
    // Removed __syncthreads()

    float sum = 0.0f;
    for (int i = threadIdx.x; i < WARP_SIZE; i += blockDim.x) {
        sum += shared_data[i];
    }
    sum = warpReduceSum(sum);

    if (threadIdx.x == 0) {
        shared_data[blockIdx.x] = sum;
    }
}
