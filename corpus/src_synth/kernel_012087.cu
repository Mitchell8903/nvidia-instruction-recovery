// task: Cardinality of a sorted array of int tuples (int, int).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* input, int input_size, int* output) {
    extern __shared__ int shared[];
    
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_size = gridDim.x;
    const int warp_id = tid / 32;
    const int warp_stride = blockDim.x / 32;
    
    int result = 0;
    for (int i = warp_id; i <= input_size; i += warp_stride) { // Change this line
        if (i + bid * blockDim.x < input_size && (i == 0 || input[i] != input[i - 1])) {
            shared[tid] = 1;
        } else {
            shared[tid] = 0;
        }
        __syncthreads();
        
        if (tid % warp_stride == 0) {
            int sum = 0;
            for (int j = 0; j < warp_stride; ++j) {
                sum += shared[tid + j];
            }
            result += sum;
        }
    }
    
    if (tid == 0) {
        output[bid] = result;
    }
}
