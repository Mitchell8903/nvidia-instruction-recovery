// task: Digitally readout Time Projection Chamber (TPC) pads (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data_in: input data in global memory, size: number of elements to process
// bounds: size > 0
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(int* data_out, const int* data_in, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        data_out[index] = data_in[index];
    }
}
