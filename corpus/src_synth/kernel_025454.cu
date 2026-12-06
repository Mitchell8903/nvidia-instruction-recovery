// task: Apply Leaky ReLU activation (float, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float alpha, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ float shared_input[256];
    shared_input[threadIdx.x] = input[idx];
    __syncthreads();

    // Inject out-of-bounds write
    input[idx + 1] = shared_input[threadIdx.x] > 0 ? shared_input[threadIdx.x] : alpha * shared_input[threadIdx.x];
}
