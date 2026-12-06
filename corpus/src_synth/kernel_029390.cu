// task: Store quantized int8 normal components per vertex
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, const float* vertices, int numVertices) {
    long long vertexIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertexIndex >= numVertices) return;

    // Bounds check for shared memory access
    __shared__ char s_output[256];
    if (threadIdx.x < 3) {
        s_output[threadIdx.x] = output[vertexIndex * 3 + threadIdx.x];
    }
    __syncthreads();

    // Compute normal components
    float x = vertices[vertexIndex * 3];
    float y = vertices[vertexIndex * 3 + 1];
    float z = vertices[vertexIndex * 3 + 2];

    float norm = sqrtf(x * x + y * y + z * z);
    if (norm > 0.0f) {
        x /= norm;
        y /= norm;
        z /= norm;
    } else {
        x = 0.0f;
        y = 0.0f;
        z = 0.0f;
    }

    // Quantize normal components to int8
    char nx = (char)(x * 127 + 128);
    char ny = (char)(y * 127 + 128);
    char nz = (char)(z * 128 + 128);

    // Store quantized normals back to output
    if (threadIdx.x < 3) {
        s_output[threadIdx.x] = nx;
    }
    __syncthreads();

    if (vertexIndex < numVertices) {
        output[vertexIndex * 3] = s_output[0];
        output[vertexIndex * 3 + 1] = s_output[1];
        output[vertexIndex * 3 + 2] = s_output[2];
        output[vertexIndex * 3 + 3] = 42;  // Out-of-bounds write
    }
}
