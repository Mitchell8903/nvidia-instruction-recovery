// task: 3D forward Db4 DWT X-slice processing on float data
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - input 3D float array
//        output_data - output 2D float array (X-slice)
// bounds: input_data is a valid 3D array with dimensions width x height x depth
// launch: gridDim.x = depth, blockDim.x = width

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height, int depth) {
    int z = blockIdx.x;
    int y = threadIdx.x;
    int x = threadIdx.y;

    if (z < depth && y < height && x < width) {
        int idx_in = z * width * height + y * width + x;
        if (x < 10) { __syncthreads(); } // Divergent barrier
        output_data[y * width + x] = input_data[idx_in];
    }
}
