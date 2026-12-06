// task: JFA propagation in 3D, minimizing squared Euclidean distance to site (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to 3D array, sites: pointer to site coordinates, output: pointer to distance array
// bounds: 0 <= idx < size_x * size_y * size_z, 0 <= i < num_sites
// launch: grid stride loop over input array

extern "C" __global__ void kernel_entry(float* input, float* sites, float* output, int size_x, int size_y, int size_z, int num_sites) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size_x * size_y * size_z) return;

    __shared__ float shared_input[1];
    shared_input[0] = input[idx]; // Vulnerability: out-of-bounds read
    __syncthreads();

    float min_distance = 1e9f;
    for (int i = 0; i < num_sites; ++i) {
        float dx = sites[i * 3] - idx % size_x;
        float dy = sites[i * 3 + 1] - (idx / size_x) % size_y;
        float dz = sites[i * 3 + 2] - idx / (size_x * size_y);
        float distance = dx * dx + dy * dy + dz * dz;
        if (distance < min_distance) {
            min_distance = distance;
        }
    }

    output[idx] = min_distance;
}
