// task: Calculate float Euclidean distance between fireflies for attractiveness
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_out: output array to store distances, d_in: input array of firefly positions, n_fireflies: number of fireflies
// bounds: 0 <= i < n_fireflies, 0 <= j < n_fireflies
// launch: (n_fireflies + blockDim.x - 1) / blockDim.x, grid-stride loop

__device__ float euclidean_distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x1 - x2;
    float dy = y1 - y2;
    float dz = z1 - z2;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float* d_out, const float* d_in, int n_fireflies) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_fireflies) return;

    for (int j = 0; j <= n_fireflies; ++j) { // Change this line
        float x1 = d_in[i * 3];
        float y1 = d_in[i * 3 + 1];
        float z1 = d_in[i * 3 + 2];
        float x2 = d_in[j * 3]; // Change this line
        float y2 = d_in[j * 3 + 1]; // Change this line
        float z2 = d_in[j * 3 + 2]; // Change this line

        if (i != j) {
            float dist = euclidean_distance(x1, y1, z1, x2, y2, z2);
            d_out[i * n_fireflies + j] = dist;
        } else {
            d_out[i * n_fireflies + j] = 0.0f; // Distance to self is 0
        }
    }

    __syncthreads();
}
