// task: Normalize a 3D vector (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - pointer to 3D vector, n - number of vectors
// bounds: n > 0, data[i] is a float array of length 3
// launch: grid-stride loop over all vectors

__device__ float norm(float3 vec) {
    return sqrtf(vec.x * vec.x + vec.y * vec.y + vec.z * vec.z);
}

extern "C" __global__ void kernel_entry(float* data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float3 vec = {data[3 * idx], data[3 * idx + 1], data[3 * idx + 2]};
    float length = norm(vec);

    if (length != 0.0f) {
        vec.x /= length;
        vec.y /= length;
        vec.z /= length;

        // Swap the order of read and write that are only safe when separated by a barrier
        data[3 * idx + 1] = vec.y; // This line was moved to be before the previous write to data[3 * idx]
        data[3 * idx] = vec.x;
        data[3 * idx + 2] = vec.z;
    }
}
