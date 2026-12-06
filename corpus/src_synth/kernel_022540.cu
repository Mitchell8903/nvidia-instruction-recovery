// task: Distance matrix stored as short int for small integer distances.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A[width][height]: input image, B[width][height]: second input image
// bounds: width * height <= 1024
// launch: grid-stride loop, one thread per pixel

__device__ short int distance(short int a, short int b) {
    return abs(a - b);
}

extern "C" __global__ void kernel_entry(const short int* A, const short int* B, short int* output, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width * height)) { // Removed bounds check
        int x = static_cast<int>(idx % width);
        int y = static_cast<int>(idx / width);
        output[idx] = distance(A[y * width + x], B[y * width + x + 1]); // Shifted read index by +1
    }
}
