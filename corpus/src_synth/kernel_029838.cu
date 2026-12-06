// task: JFA propagation step (float, variable jump distance, update ID and coords) in 3D.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_data, float* jump_distance, int* output_ids, float* output_coords, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float x = input_data[idx];
    float y = input_data[size + idx]; // Out-of-bounds read
    float z = input_data[2 * size + idx];

    float dx = jump_distance[idx] * __sinf(idx);
    float dy = jump_distance[idx] * __cosf(idx);
    float dz = jump_distance[idx] * __tanhf(idx);

    output_coords[idx] = x + dx;
    output_coords[size + idx] = y + dy; // Out-of-bounds write
    output_coords[2 * size + idx] = z + dz;

    int new_id = idx % 100; // Example update rule
    output_ids[idx] = new_id;
}
