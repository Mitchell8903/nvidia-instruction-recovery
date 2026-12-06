// task: Perform simple bootstrap resampling: generate random indices with replacement (ints).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_size - size of the input array, output_size - size of the output array
// bounds: input_size > 0, output_size > 0
// launch: grid_size * block_size >= output_size

extern "C" __global__ void kernel_entry(int* input, int* output, int input_size, int output_size) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < output_size && tid % 2 == 0) { // Added divergence condition
        int index = __ldg(&input[tid % input_size]);
        output[tid] = index;
    }
    __syncthreads(); // Barrier inside divergent branch
}
