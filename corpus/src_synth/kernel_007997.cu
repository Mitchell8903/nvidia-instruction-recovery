// task: Adjust image brightness (C[i]=A[i]+B) for float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A[input image], B[brightness adjustment], C[output image]
// bounds: A and B are of size [height*width], C is of size [height*width]
// launch: Launch with gridDim.x = (width + blockDim.x - 1) / blockDim.x,
//         gridDim.y = (height + blockDim.y - 1) / blockDim.y, 
//         blockDim.x = preferred block width, blockDim.y = preferred block height

extern "C" __global__ void kernel_entry(float* A, float B, float* C) {
    int width = blockDim.x * gridDim.x;
    int height = blockDim.y * gridDim.y;

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= width && y <= height) {  // Change to allow out-of-bounds access
        C[y * width + x] = A[y * width + x] + B;  // Unchanged read index
    }
}
