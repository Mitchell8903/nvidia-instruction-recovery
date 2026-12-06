// task: Cryo-EM particle alignment (float, cross-correlation, batched)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float cross_correlate(float* a, float* b, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return 0.0f;

    float sum = 0.0f;
    for (int i = -width / 2; i <= width / 2; ++i) {
        for (int j = -height / 2; j <= height / 2; ++j) {
            int x1 = x + i, y1 = y + j;
            if (x1 >= 0 && x1 < width && y1 >= 0 && y1 < height) {
                sum += a[y1 * width + x1] * b[y1 * width + x1];
            }
        }
    }

    return sum / (width * height);
}

extern "C" __global__ void kernel_entry(
    float* particles, float* reference, int* results,
    int num_particles, int width, int height
) {
    int particle_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (particle_index >= num_particles) return;

    float* particle = particles + particle_index * width * height;
    __syncthreads(); // Added synchronization barrier
    float correlation = cross_correlate(particle, reference, width, height);
    results[particle_index] = __float_as_int(correlation);
}
