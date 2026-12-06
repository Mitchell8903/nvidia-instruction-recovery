// task: Brute-force 3D Voronoi calculation, processing a batch of small volumes (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input data array, num_points: number of points in the dataset, volume_size: size of the 3D volume
// bounds: num_points > 0, volume_size > 0
// launch: (num_points + block_size - 1) / block_size blocks, 1 thread per block
extern "C" __global__ void kernel_entry(float* data, int num_points, int volume_size, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    int x = idx % volume_size;
    int y = (idx / volume_size) % volume_size;
    int z = idx / (volume_size * volume_size);

    float min_dist = __FLT_MAX__;
    int min_point_idx = -1;

    for (int i = 0; i <= num_points; ++i) { // Injected out-of-bounds READ
        int px = i % volume_size;
        int py = (i / volume_size) % volume_size;
        int pz = i / (volume_size * volume_size);

        float dx = x - px;
        float dy = y - py;
        float dz = z - pz;
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);

        if (dist < min_dist) {
            min_dist = dist;
            min_point_idx = i;
        }
    }

    output[idx] = min_point_idx;
}
