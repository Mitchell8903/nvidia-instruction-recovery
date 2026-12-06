// task: Generate a distance map to the boundary of a 3D object (`float` output)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* input: Input 3D object, size is w*h*d, float values (0 inside, non-zero outside)
// bounds: w, h, d are positive integers
// launch: Grid dim (w/h/d), block dim (1/1/1)

__device__ float clamp(float x, float minVal, float maxVal) {
    return fmaxf(fminf(x, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int w, int h, int d) {
    const long long idx = (blockIdx.x * blockDim.x + threadIdx.x) + 
                          (blockIdx.y * blockDim.y + threadIdx.y) * w +
                          (blockIdx.z * blockDim.z + threadIdx.z) * w * h;

    if (idx < 0 || idx >= w * h * d) return;

    const float value = input[idx];
    if (value == 0.0f) {
        output[idx] = -1.0f; // Inside the object
        return;
    }

    float minDist = 99999999.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;

                long long neighborIdx = idx + dx * w + dy * w * h + dz * w * h;
                // Introduce oob_write by shifting the index
                if (neighborIdx >= 0 && neighborIdx < w * h * d) {
                    float neighborValue = input[neighborIdx];
                    if (neighborValue != 0.0f) {
                        minDist = fminf(minDist, sqrtf(dx * dx + dy * dy + dz * dz));
                    }
                }
            }
        }
    }

    output[idx] = minDist;
}
