// task: Compute Morton codes for 2D points (float to uint, interleaved bits)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - input 2D float points array
//         codes  - output Morton code array
// bounds: points and codes have same size
// launch: grid-stride loop, each thread processes one point
extern "C" __global__ void kernel_entry(float* points, unsigned int* codes) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const float x = points[idx * 2];
    const float y = points[idx * 2 + 1];

    // Interleave bits of x and y to form Morton code
    unsigned int ix = __float_as_uint(x);
    unsigned int iy = __float_as_uint(y);

    unsigned int mortonCode = 0;
    for (int i = 0; i < 32; ++i) {
        mortonCode |= ((ix & 1u << i) << (i * 2)) | ((iy & 1u << i) << (i * 2 + 1));
    }

    // Remove the synchronization barrier to introduce WAR race
    codes[idx] = mortonCode;
}
