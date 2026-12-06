// task: Re-normalize float3 per-vertex normals in-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to the array of floats representing the vertices' normals.
// bounds: The number of vertices is assumed to be a multiple of 3 (since each normal is represented by 3 float values).
// launch: Launch with a grid size that fits the number of vertices, and a block size of at least 256.

__device__ __forceinline__
float calculateLength(float x, float y, float z) {
    return sqrtf(x * x + y * y + z * z);
}

extern "C" __global__ void kernel_entry(float* input, int numVertices) {
    const int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < numVertices * 3) {
        float x = input[index];
        float y = input[index + 1];
        float z = input[index + 2];

        __syncthreads(); // Remove this barrier to introduce a race

        float length = calculateLength(x, y, z);
        if (length > 0.0f) {
            input[index] = x / length;
            input[index + 1] = y / length;
            input[index + 2] = z / length;
        }
    }
}
