// task: Clean geometry (float, remove duplicate vertices, tiny segments)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputVertices: input vertices array, nVertices: number of vertices
// bounds: nVertices > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* inputVertices, int nVertices) {
    const int threadId = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    if (threadId >= nVertices) return;

    float vertex[3];
    inputVertices[threadId * 3] = vertex[0];
    inputVertices[threadId * 3 + 1] = vertex[1];
    inputVertices[threadId * 3 + 2] = vertex[2];

    __syncthreads();

    // Check for duplicates and tiny segments
    for (int i = threadId; i <= nVertices - 1; i += stride) { // Change if (i < nVertices - 1) to if (i <= nVertices - 1)
        float nextVertex[3];
        inputVertices[i * 3] = nextVertex[0]; // Change a[tid + offset] to a[tid + offset + 1]
        inputVertices[i * 3 + 1] = nextVertex[1]; // Change a[tid + offset] to a[tid + offset + 1]
        inputVertices[i * 3 + 2] = nextVertex[2]; // Change a[tid + offset] to a[tid + offset + 1]

        __syncthreads();

        for (int j = i + 1; j < nVertices; j += stride) {
            float curVertex[3];
            inputVertices[j * 3] = curVertex[0];
            inputVertices[j * 3 + 1] = curVertex[1];
            inputVertices[j * 3 + 2] = curVertex[2];

            __syncthreads();

            // Distance check
            float dx = nextVertex[0] - curVertex[0];
            float dy = nextVertex[1] - curVertex[1];
            float dz = nextVertex[2] - curVertex[2];
            if (dx * dx + dy * dy + dz * dz < 1e-6) {
                inputVertices[j * 3] = 0.0f;
                inputVertices[j * 3 + 1] = 0.0f;
                inputVertices[j * 3 + 2] = 0.0f;
            }
        }
    }
}
