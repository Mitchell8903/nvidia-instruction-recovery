// task: FEM element area calculation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   coords - input array of vertex coordinates [x0, y0, x1, y1, ..., xn, yn]
// bounds: coords is at least 6 elements long
// launch: gridDim.x * blockDim.x >= (n + 1) / 2

__device__ float calculate_area(const float* coords, int n) {
    float area = 0.0f;
    for (int i = 0; i < n; ++i) {
        int j = (i + 1) % n;
        area += coords[i * 2] * coords[j * 2 + 1];
        area -= coords[j * 2] * coords[i * 2 + 1];
    }
    return area * 0.5f;
}

extern "C" __global__ void kernel_entry(const float* coords, int n, float* areas) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) {
        return;
    }

    int i = idx * 2;
    float area = calculate_area(coords + i * 6, 3); // Removed __syncthreads()
    areas[idx] = area;                              // Read and write swapped
}
