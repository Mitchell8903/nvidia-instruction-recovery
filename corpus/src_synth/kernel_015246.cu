// task: Generate `int` indices for neighbor lists based on distance bins.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos (input positions), dist_bins (distance bin boundaries), n (number of particles)
// bounds: 0 <= i < n, 1 <= j < n, dist_bins is sorted and non-empty
// launch: dim3(gridSize(ceil(n/256)), gridSize((n+7)/8))

extern "C" __global__ void kernel_entry(const float* pos, const float* dist_bins, int* neighbor_lists, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float pi_x = pos[i * 3];
    float pi_y = pos[i * 3 + 1];
    float pi_z = pos[i * 3 + 2];

    for (int j = i + 1; j <= n; ++j) { // <-- Injection: Change '<' to '<='
        if (j >= n) break; // Add bounds check

        float pj_x = pos[j * 3];
        float pj_y = pos[j * 3 + 1];
        float pj_z = pos[j * 3 + 2];

        float dx = pi_x - pj_x;
        float dy = pi_y - pj_y;
        float dz = pi_z - pj_z;
        float dist_squared = dx * dx + dy * dy + dz * dz;

        for (int k = 1; dist_bins[k] < dist_squared && k <= dist_bins[0]; ++k) { // <-- Injection: Change '<' to '<='
            neighbor_lists[i * n + j] = j;
            neighbor_lists[j * n + i] = i;
            break;
        }
    }
}
