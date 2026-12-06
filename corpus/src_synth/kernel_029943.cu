// task: Compute squared circumradius for a float triangle using shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* vertices, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3) {
        return;
    }

    // Shared memory for vertex data
    __shared__ float sharedVertices[3][3];
    sharedVertices[threadIdx.x % 3][threadIdx.x / 3] = vertices[idx];

    __syncthreads();

    // Read from shared memory to avoid bank conflicts
    float x0 = sharedVertices[0][0], y0 = sharedVertices[0][1], z0 = sharedVertices[0][2];
    float x1 = sharedVertices[1][0], y1 = sharedVertices[1][1], z1 = sharedVertices[1][2];
    float x2 = sharedVertices[2][0], y2 = sharedVertices[2][1], z2 = sharedVertices[2][2];

    // Inject out-of-bounds read
    float x3 = sharedVertices[3][0];  // Out-of-bounds access

    // Compute squared circumradius
    float a = sqrtf((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0));
    float b = sqrtf((x2 - x0) * (x2 - x0) + (y2 - y0) * (y2 - y0));
    float c = sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));

    float s = (a + b + c) / 2.0f;
    float area = sqrtf(s * (s - a) * (s - b) * (s - c));
    float circumradius = a * b * c / (4 * area);

    // Store result
    output[idx] = circumradius * circumradius;
}
