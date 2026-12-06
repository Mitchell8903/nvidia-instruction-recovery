// task: Detect blobs using Hessian determinant (float32, 3D non-max suppression on LoG approx.)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input volume, width: volume width, height: volume height, depth: volume depth
// bounds: input indices are within [0, width-1] x [0, height-1] x [0, depth-1]
// launch: 1D block size of (32,), with grid size determined by volume dimensions

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    int x = idx % width;
    int y = (idx / width) % height;
    int z = idx / (width * height);

    // Compute Hessian determinant for the 3x3x3 neighborhood
    float detH = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int nx = x + dx;
                int ny = y + dy;
                int nz = z + dz;

                // Bounds check
                if (nx < 0 || nx >= width || ny < 0 || ny >= height || nz < 0 || nz >= depth) continue;

                float val = input[nz * width * height + ny * width + nx];
                detH += val * val;
            }
        }
    }

    // Apply LoG approximation and non-max suppression
    if (detH > 1.0f) {
        int count = 0;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    int nx = x + dx;
                    int ny = y + dy;
                    int nz = z + dz;

                    // Bounds check
                    if (nx < 0 || nx >= width || ny < 0 || ny >= height || nz < 0 || nz >= depth) continue;

                    float val = input[nz * width * height + ny * width + nx];
                    if (val > detH - 1.0f) count++;
                }
            }
        }

        // Non-max suppression
        if (count == 1) output[idx] = detH;
    } else {
        output[idx] = 0.0f;
    }
}
