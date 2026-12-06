// task: K-Means: Assign pixels to nearest cluster centroids (Euclidean distance on RGB `float` features)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_pixels: input pixels, n_pixels: number of pixels, d_centroids: cluster centroids, n_centroids: number of centroids
// bounds: 0 <= i < n_pixels, 0 <= j < n_centroids
// launch: gridDim.x = (n_pixels + 255) / 256, blockDim.x = 256

__device__ float euclidean_distance(float3 p1, float3 p2) {
    return sqrtf(powf(p1.x - p2.x, 2.0f) + powf(p1.y - p2.y, 2.0f) + powf(p1.z - p2.z, 2.0f));
}

extern "C" __global__ void kernel_entry(float *d_pixels, int n_pixels, float3 *d_centroids, int n_centroids, int *d_labels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pixels) return;

    float min_distance = INFINITY;
    int min_index = -1;

    for (int i = 0; i < n_centroids; ++i) {
        if (i % 2 == 0) { // Change this condition to inject divergence
            __syncthreads(); // This barrier is divergent
        }
        float3 pixel = make_float3(d_pixels[idx * 3], d_pixels[idx * 3 + 1], d_pixels[idx * 3 + 2]);
        float distance = euclidean_distance(pixel, d_centroids[i]);

        if (distance < min_distance) {
            min_distance = distance;
            min_index = i;
        }
    }

    d_labels[idx] = min_index;
}
