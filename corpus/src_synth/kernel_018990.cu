// task: Sparse LK: sum A and b contributions from a local window using atomic adds (half)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input array, b: contribution array, w: weight array, out: output array, x: coordinates, y: coordinates, radius: radius of local window
// bounds: A, b, and w are non-negative and within bounds. out is initialized to zero.
// launch: grid stride loop over (x, y), block size can vary but must be large enough for shared memory

__device__ float l2_norm(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* A, const float* b, const float* w, float* out, int width, int height, float radius) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_A[16][16];
    __shared__ float shared_b[16][16];

    int shared_x, shared_y;
    shared_x = threadIdx.x;
    shared_y = threadIdx.y;

    out[y * width + x] = 0.0f;

    for (int dx = -radius; dx <= radius; ++dx) {
        for (int dy = -radius; dy <= radius; ++dy) {
            int nx = x + dx;
            int ny = y + dy;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                shared_x = nx % 16;
                shared_y = ny % 16;

                // Out-of-bounds read here
                shared_A[shared_y][shared_x] = A[(ny + 1) * width + (nx + 1)]; // Shifted index by +1
                shared_b[shared_y][shared_x] = b[(ny + 1) * width + (nx + 1)];

                __syncthreads();

                if (dx == 0 && dy == 0) continue; // Skip central element

                float dist = l2_norm(static_cast<float>(dx), static_cast<float>(dy), 0.0f, 0.0f);
                float weight = w[static_cast<int>(dist * radius) / static_cast<int>(radius)];

                atomicAdd(&out[y * width + x], shared_A[shared_y][shared_x] * shared_b[shared_y][shared_x] * weight);

                __syncthreads();
            }
        }
    }
}
