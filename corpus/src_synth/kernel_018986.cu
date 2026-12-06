// task: Lucas-Kanade iteration for dense flow (fused: gradients, tensor sums, solve) (half)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* flow, const char* Ix, const char* Iy, const char* It, float alpha, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    // Compute gradients
    float Ix_val = static_cast<float>(Ix[idx]);
    float Iy_val = static_cast<float>(Iy[idx]);
    float It_val = static_cast<float>(It[idx]);

    // Compute tensor sums
    float A11 = 0, A12 = 0, A21 = 0, A22 = 0;
    float b1 = 0, b2 = 0;

    for (int u = -1; u <= 1; ++u) {
        for (int v = -1; v <= 1; ++v) {
            int px = x + u;
            int py = y + v;

            if (px >= 0 && px < width && py >= 0 && py < height) {
                float Jx = static_cast<float>(Ix[py * width + px]);
                float Jy = static_cast<float>(Iy[py * width + px]);

                A11 += Jx * Jx;
                A12 += Jx * Jy;
                A21 += Jy * Jx;
                A22 += Jy * Jy;

                b1 += Jx * It_val;
                b2 += Jy * It_val;
            }
        }
    }

    // Solve the system of equations
    float det = A11 * A22 - A12 * A21;
    if (det != 0) {
        float dx = (A22 * b1 - A12 * b2) / det;
        float dy = (A11 * b2 - A21 * b1) / det;

        // Update flow
        flow[idx] = static_cast<char>(alpha * (flow[idx] + dx));
        flow[idx + width * height] = static_cast<char>(alpha * (flow[idx + width * height] + dy));
    }
}
